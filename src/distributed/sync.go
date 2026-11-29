// Package distributed defines stable run and worker identity contracts.
// Transport, collectives, and worker orchestration are implemented in P10.
package distributed

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// SyncPolicy mengidentifikasi kebijakan sinkronisasi parameter/optimizer.
type SyncPolicy uint8

const (
	// SyncPolicyAllReduce adalah sinkronisasi dengan all-reduksi gradien.
	SyncPolicyAllReduce SyncPolicy = iota + 1
	// SyncPolicyBroadcast adalah sinkronisasi dengan broadcast parameter dari root.
	SyncPolicyBroadcast
	// SyncPolicyRing adalah sinkronisasi dengan ring all-reduksi.
	SyncPolicyRing
)

// String mengembalikan nama kanonik kebijakan sinkronisasi.
func (p SyncPolicy) String() string {
	switch p {
	case SyncPolicyAllReduce:
		return "all_reduce"
	case SyncPolicyBroadcast:
		return "broadcast"
	case SyncPolicyRing:
		return "ring"
	default:
		return fmt.Sprintf("sync_policy(%d)", p)
	}
}

// OptimizerSyncPolicy mengonfigurasi sinkronisasi optimizer antar worker.
type OptimizerSyncPolicy struct {
	// Policy adalah jenis sinkronisasi yang digunakan.
	Policy SyncPolicy
	// Root adalah rank root untuk broadcast policy (diabaikan untuk all_reduce dan ring).
	Root uint32
	// Interval adalah interval sinkronisasi dalam jumlah batch.
	Interval int
	// Timeout adalah batas waktu untuk setiap operasi sinkronisasi.
	Timeout time.Duration
	// Averaging adalah apakah gradien dibagi dengan world size (rata-rata).
	Averaging bool
}

// DefaultOptimizerSyncPolicy mengembalikan kebijakan default yang aman.
func DefaultOptimizerSyncPolicy() OptimizerSyncPolicy {
	return OptimizerSyncPolicy{
		Policy:    SyncPolicyAllReduce,
		Root:      0,
		Interval:  1,
		Timeout:   60 * time.Second,
		Averaging: true,
	}
}

// Validate memastikan kebijakan sinkronisasi konsisten dan valid.
func (p OptimizerSyncPolicy) Validate() error {
	if p.Policy == 0 {
		return fmt.Errorf("%w: sync policy must be set", errs.ErrInvalidArgument)
	}
	if p.Interval <= 0 {
		return fmt.Errorf("%w: sync interval must be positive", errs.ErrInvalidArgument)
	}
	if p.Timeout <= 0 {
		return fmt.Errorf("%w: sync timeout must be positive", errs.ErrInvalidArgument)
	}
	if p.Policy == SyncPolicyBroadcast && p.Root == 0 {
		// Root 0 adalah default yang valid
	}
	return nil
}

// SyncManager mengelola sinkronisasi parameter dan optimizer antar worker.
type SyncManager struct {
	mu        sync.Mutex
	engine    *CollectiveEngine
	rank      uint32
	worldSize uint32
	policy    OptimizerSyncPolicy
	// batchCounter adalah hitungan batch untuk interval sinkronisasi.
	batchCounter int
	// lastSyncedBatch adalah batch terakhir yang disinkronkan.
	lastSyncedBatch int
}

// NewSyncManager membuat manager sinkronisasi baru.
func NewSyncManager(engine *CollectiveEngine, rank uint32, worldSize uint32, policy OptimizerSyncPolicy) *SyncManager {
	return &SyncManager{
		engine:    engine,
		rank:      rank,
		worldSize: worldSize,
		policy:    policy,
	}
}

// SyncGradients melakukan sinkronisasi gradien antar worker sesuai kebijakan.
// Returns true jika sinkronisasi dilakukan, false jika belum sampai interval.
func (m *SyncManager) SyncGradients(ctx context.Context, grads []float32, batchNum int) ([]float32, bool, error) {
	if m.engine == nil {
		return nil, false, fmt.Errorf("%w: collective engine is nil", errs.ErrInvalidArgument)
	}

	m.mu.Lock()
	m.batchCounter = batchNum
	shouldSync := (batchNum - m.lastSyncedBatch) >= m.policy.Interval
	m.mu.Unlock()

	if !shouldSync {
		return grads, false, nil
	}

	switch m.policy.Policy {
	case SyncPolicyAllReduce:
		result, err := m.engine.AllReduce(ctx, &Tensor{
			Data:  float32sToBytes(grads),
			DType: "float32",
			Shape: []int64{int64(len(grads))},
		})
		if err != nil {
			return nil, false, fmt.Errorf("all reduce gradients: %w", err)
		}
		resultGrads := bytesToFloat32s(result.Data)
		if m.policy.Averaging {
			worldSize := float32(m.worldSize)
			for i := range resultGrads {
				resultGrads[i] /= worldSize
			}
		}
		m.mu.Lock()
		m.lastSyncedBatch = batchNum
		m.mu.Unlock()
		return resultGrads, true, nil

	case SyncPolicyBroadcast:
		result, err := m.engine.Broadcast(ctx, &Tensor{
			Data:  float32sToBytes(grads),
			DType: "float32",
			Shape: []int64{int64(len(grads))},
		}, m.policy.Root)
		if err != nil {
			return nil, false, fmt.Errorf("broadcast gradients: %w", err)
		}
		resultGrads := bytesToFloat32s(result.Data)
		m.mu.Lock()
		m.lastSyncedBatch = batchNum
		m.mu.Unlock()
		return resultGrads, true, nil

	case SyncPolicyRing:
		// Ring all-reduksi adalah implementasi all-reduksi dengan pendekatan ring.
		result, err := m.engine.AllReduce(ctx, &Tensor{
			Data:  float32sToBytes(grads),
			DType: "float32",
			Shape: []int64{int64(len(grads))},
		})
		if err != nil {
			return nil, false, fmt.Errorf("ring all reduce gradients: %w", err)
		}
		resultGrads := bytesToFloat32s(result.Data)
		if m.policy.Averaging {
			worldSize := float32(m.worldSize)
			for i := range resultGrads {
				resultGrads[i] /= worldSize
			}
		}
		m.mu.Lock()
		m.lastSyncedBatch = batchNum
		m.mu.Unlock()
		return resultGrads, true, nil

	default:
		return nil, false, fmt.Errorf("%w: unsupported sync policy %q", errs.ErrInvalidArgument, m.policy.Policy)
	}
}

// SyncParameters melakukan sinkronisasi parameter model dari root ke semua worker.
func (m *SyncManager) SyncParameters(ctx context.Context, params []float32, root uint32) ([]float32, error) {
	if m.engine == nil {
		return nil, fmt.Errorf("%w: collective engine is nil", errs.ErrInvalidArgument)
	}

	result, err := m.engine.Broadcast(ctx, &Tensor{
		Data:  float32sToBytes(params),
		DType: "float32",
		Shape: []int64{int64(len(params))},
	}, root)
	if err != nil {
		return nil, fmt.Errorf("broadcast parameters: %w", err)
	}
	return bytesToFloat32s(result.Data), nil
}

// ShouldSync melaporkan apakah sinkronisasi harus dilakukan pada batch tertentu.
func (m *SyncManager) ShouldSync(batchNum int) bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return (batchNum - m.lastSyncedBatch) >= m.policy.Interval
}

// Policy mengembalikan kebijakan sinkronisasi yang digunakan.
func (m *SyncManager) Policy() OptimizerSyncPolicy {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.policy
}

// SetPolicy mengubah kebijakan sinkronisasi.
func (m *SyncManager) SetPolicy(policy OptimizerSyncPolicy) error {
	if err := policy.Validate(); err != nil {
		return err
	}
	m.mu.Lock()
	m.policy = policy
	m.mu.Unlock()
	return nil
}

// float32sToBytes mengonversi slice float32 ke byte slice (little-endian).
func float32sToBytes(floats []float32) []byte {
	bytes := make([]byte, len(floats)*4)
	for i, f := range floats {
		bits := float32ToBits(f)
		bytes[i*4] = byte(bits)
		bytes[i*4+1] = byte(bits >> 8)
		bytes[i*4+2] = byte(bits >> 16)
		bytes[i*4+3] = byte(bits >> 24)
	}
	return bytes
}

// bytesToFloat32s mengonversi byte slice ke slice float32 (little-endian).
func bytesToFloat32s(bytes []byte) []float32 {
	if len(bytes)%4 != 0 {
		return nil
	}
	floats := make([]float32, len(bytes)/4)
	for i := 0; i < len(bytes)/4; i++ {
		bits := uint32(bytes[i*4]) |
			uint32(bytes[i*4+1])<<8 |
			uint32(bytes[i*4+2])<<16 |
			uint32(bytes[i*4+3])<<24
		floats[i] = bitsToFloat32(bits)
	}
	return floats
}
