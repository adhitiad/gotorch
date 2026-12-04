// Package distributed defines stable run and worker identity contracts.
// Transport, collectives, and worker orchestration are implemented in P10.
package distributed

import (
	"errors"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

const maxDistributedInt64 = int64(^uint64(0) >> 1)

// ResourceLimits membatasi ukuran pesan, tensor, jumlah rank, dan waktu tunggu
// untuk mencegah alokasi memori tak terbatas dari peer yang tidak terpercaya.
type ResourceLimits struct {
	// MaxMessageSize membatasi ukuran payload satu pesan dalam bytes.
	MaxMessageSize int64
	// MaxTensorElements membatasi jumlah elemen dalam satu tensor.
	MaxTensorElements int64
	// MaxTensorBytes membatasi ukuran byte dalam satu tensor.
	MaxTensorBytes int64
	// MaxWorldSize membatasi jumlah rank dalam satu world.
	MaxWorldSize uint32
	// DialTimeout waktu tunggu maksimum untuk membuka koneksi.
	DialTimeout time.Duration
	// RPCTimeout waktu tunggu maksimum untuk satu permintaan-request-response.
	RPCTimeout time.Duration
	// CollectiveTimeout waktu tunggu maksimum untuk satu operasi kolektif.
	CollectiveTimeout time.Duration
	// HeartbeatInterval interval waktu antara dua heartbeat.
	HeartbeatInterval time.Duration
	// HeartbeatTimeout waktu tunggu maksimum sebelum worker dianggap mati.
	HeartbeatTimeout time.Duration
}

// DefaultResourceLimits mengembalikan batas default yang aman.
func DefaultResourceLimits() ResourceLimits {
	return ResourceLimits{
		MaxMessageSize:    1 << 20, // 1 MiB
		MaxTensorElements: 1 << 20, // 1 juta elemen
		MaxTensorBytes:    1 << 30, // 1 GiB
		MaxWorldSize:      64,
		DialTimeout:       DefaultDialTimeout,
		RPCTimeout:        DefaultRPCTimeout,
		CollectiveTimeout: 60 * time.Second,
		HeartbeatInterval: 5 * time.Second,
		HeartbeatTimeout:  15 * time.Second,
	}
}

// Validate memastikan batas-batas konsisten dan positif.
func (l ResourceLimits) Validate() error {
	if l.MaxMessageSize <= 0 {
		return fmt.Errorf("%w: max message size must be positive", errs.ErrInvalidArgument)
	}
	if l.MaxTensorElements <= 0 {
		return fmt.Errorf("%w: max tensor elements must be positive", errs.ErrInvalidArgument)
	}
	if l.MaxTensorBytes <= 0 {
		return fmt.Errorf("%w: max tensor bytes must be positive", errs.ErrInvalidArgument)
	}
	if l.MaxWorldSize == 0 {
		return fmt.Errorf("%w: max world size must be positive", errs.ErrInvalidArgument)
	}
	if l.DialTimeout <= 0 {
		return fmt.Errorf("%w: dial timeout must be positive", errs.ErrInvalidArgument)
	}
	if l.RPCTimeout <= 0 {
		return fmt.Errorf("%w: rpc timeout must be positive", errs.ErrInvalidArgument)
	}
	if l.CollectiveTimeout <= 0 {
		return fmt.Errorf("%w: collective timeout must be positive", errs.ErrInvalidArgument)
	}
	if l.HeartbeatInterval <= 0 {
		return fmt.Errorf("%w: heartbeat interval must be positive", errs.ErrInvalidArgument)
	}
	if l.HeartbeatTimeout <= 0 {
		return fmt.Errorf("%w: heartbeat timeout must be positive", errs.ErrInvalidArgument)
	}
	if l.HeartbeatTimeout <= l.HeartbeatInterval {
		return fmt.Errorf("%w: heartbeat timeout must be greater than heartbeat interval", errs.ErrInvalidArgument)
	}
	return nil
}

// ResourceLimitError adalah error yang dikembalikan saat batas sumber daya melampaui ambang.
type ResourceLimitError struct {
	Limit   string
	Actual  int64
	Allowed int64
}

func (e *ResourceLimitError) Error() string {
	return fmt.Sprintf("%s limit exceeded: actual %d, allowed %d", e.Limit, e.Actual, e.Allowed)
}

// IsResourceLimit melaporkan apakah err adalah ResourceLimitError.
func IsResourceLimit(err error) bool {
	var re *ResourceLimitError
	return err != nil && errors.As(err, &re)
}

// MessageLimitChecker memeriksa apakah pesan melebihi batas ukuran payload.
type MessageLimitChecker struct {
	limits ResourceLimits
}

// NewMessageLimitChecker membuat pemeriksa batas pesan baru.
func NewMessageLimitChecker(limits ResourceLimits) *MessageLimitChecker {
	return &MessageLimitChecker{limits: limits}
}

// Check memeriksa apakah ukuran payload pesan melebihi batas.
func (c *MessageLimitChecker) Check(msg *Message) error {
	if msg == nil {
		return fmt.Errorf("%w: nil message", errs.ErrInvalidArgument)
	}
	if int64(len(msg.Payload)) > c.limits.MaxMessageSize {
		return &ResourceLimitError{
			Limit:   "message_size",
			Actual:  int64(len(msg.Payload)),
			Allowed: c.limits.MaxMessageSize,
		}
	}
	return nil
}

// TensorLimitChecker memeriksa apakah tensor melebihi batas elemen atau byte.
type TensorLimitChecker struct {
	limits ResourceLimits
}

// NewTensorLimitChecker membuat pemeriksa batas tensor baru.
func NewTensorLimitChecker(limits ResourceLimits) *TensorLimitChecker {
	return &TensorLimitChecker{limits: limits}
}

// Check memeriksa apakah tensor melebihi batas elemen atau byte.
func (c *TensorLimitChecker) Check(numElements int64, elementSize int64) error {
	if numElements < 0 || elementSize < 0 {
		return fmt.Errorf("%w: tensor element count and size must be non-negative", errs.ErrInvalidArgument)
	}
	if numElements > c.limits.MaxTensorElements {
		return &ResourceLimitError{
			Limit:   "tensor_elements",
			Actual:  numElements,
			Allowed: c.limits.MaxTensorElements,
		}
	}
	if elementSize != 0 && numElements > maxDistributedInt64/elementSize {
		return &ResourceLimitError{
			Limit:   "tensor_bytes",
			Actual:  maxDistributedInt64,
			Allowed: c.limits.MaxTensorBytes,
		}
	}
	totalBytes := numElements * elementSize
	if totalBytes > c.limits.MaxTensorBytes {
		return &ResourceLimitError{
			Limit:   "tensor_bytes",
			Actual:  totalBytes,
			Allowed: c.limits.MaxTensorBytes,
		}
	}
	return nil
}

// RankLimitChecker memeriksa apakah rank dan world size melebihi batas.
type RankLimitChecker struct {
	limits ResourceLimits
}

// NewRankLimitChecker membuat pemeriksa batas rank baru.
func NewRankLimitChecker(limits ResourceLimits) *RankLimitChecker {
	return &RankLimitChecker{limits: limits}
}

// Check memeriksa apakah rank dan world size valid dan tidak melebihi batas.
func (c *RankLimitChecker) Check(rank uint32, worldSize uint32) error {
	if worldSize > c.limits.MaxWorldSize {
		return &ResourceLimitError{
			Limit:   "world_size",
			Actual:  int64(worldSize),
			Allowed: int64(c.limits.MaxWorldSize),
		}
	}
	if rank >= worldSize {
		return fmt.Errorf("%w: rank %d must be less than world size %d", errs.ErrInvalidDistributedID, rank, worldSize)
	}
	return nil
}
