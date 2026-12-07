package distributed

import (
	"context"
	"fmt"
	"math"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

const maxCollectiveChunks = 65535

// NetworkCollectiveConfig mengonfigurasi engine kolektif berbasis transport.
// Transport harus dimiliki secara eksklusif oleh engine ini; tidak boleh ada
// pembaca lain yang memanggil Recv pada transport yang sama.
type NetworkCollectiveConfig struct {
	Self      WorkerID
	Rank      uint32
	WorldSize uint32
	Workers   []WorkerID
	RunID     RunID
	Epoch     uint64
	Limits    ResourceLimits
	Transport Transport
}

// Rank mengembalikan rank konfigurasi engine jaringan ini.
func (e *NetworkCollectiveEngine) Rank() uint32 {
	if e == nil {
		return 0
	}
	return e.cfg.Rank
}

// WorldSize mengembalikan world size konfigurasi engine jaringan ini.
func (e *NetworkCollectiveEngine) WorldSize() uint32 {
	if e == nil {
		return 0
	}
	return e.cfg.WorldSize
}

// NetworkCollectiveEngine menjalankan kolektif nyata melalui Transport.
// Operasi bersifat serial dan ordered; pemanggil harus memanggil operasi yang
// sama pada semua rank dengan urutan yang sama. AllReduce dan ReduceScatter
// menjumlahkan nilai (bukan rata-rata); pemanggil yang membutuhkan rata-rata
// harus membagi dengan world size.
type NetworkCollectiveEngine struct {
	cfg       NetworkCollectiveConfig
	transport Transport
	peerRanks []uint32

	opMu    sync.Mutex
	nextSeq uint64

	recvMu       sync.Mutex
	pending      map[uint64][]*Message
	pendingBytes int64

	stateMu sync.Mutex
	failed  error
	dedupe  *MessageDedupe
}

// NewNetworkCollectiveEngine membuat engine kolektif jaringan.
func NewNetworkCollectiveEngine(cfg NetworkCollectiveConfig) (*NetworkCollectiveEngine, error) {
	if cfg.Transport == nil {
		return nil, fmt.Errorf("%w: collective transport must not be nil", errs.ErrInvalidArgument)
	}
	if cfg.Limits.MaxMessageSize == 0 && cfg.Limits.MaxTensorBytes == 0 && cfg.Limits.MaxWorldSize == 0 {
		cfg.Limits = DefaultResourceLimits()
	}
	if err := cfg.Limits.Validate(); err != nil {
		return nil, fmt.Errorf("collective limits: %w", err)
	}
	if cfg.Limits.MaxMessageSize <= collectiveHeaderBytes {
		return nil, fmt.Errorf("%w: max message size must exceed collective header", errs.ErrInvalidArgument)
	}
	// Header wire membawa TotalBytes sebagai uint32; batas yang lebih besar
	// akan terpotong sebelum validasi pengirim.
	if cfg.Limits.MaxTensorBytes > math.MaxUint32 {
		return nil, fmt.Errorf("%w: max tensor bytes %d exceeds wire limit %d", errs.ErrInvalidArgument, cfg.Limits.MaxTensorBytes, uint64(math.MaxUint32))
	}
	if err := validateIDString(string(cfg.RunID), "run ID"); err != nil {
		return nil, err
	}
	if cfg.WorldSize == 0 || cfg.Rank >= cfg.WorldSize {
		return nil, fmt.Errorf("%w: rank %d must be less than non-zero world size %d", errs.ErrInvalidDistributedID, cfg.Rank, cfg.WorldSize)
	}
	if uint64(len(cfg.Workers)) != uint64(cfg.WorldSize) {
		return nil, fmt.Errorf("%w: got %d workers for world size %d", errs.ErrInvalidDistributedID, len(cfg.Workers), cfg.WorldSize)
	}
	members := make([]Identity, cfg.WorldSize)
	for rank, worker := range cfg.Workers {
		members[rank] = Identity{
			RunID:     string(cfg.RunID),
			WorkerID:  string(worker),
			Rank:      uint32(rank),
			WorldSize: cfg.WorldSize,
			Epoch:     cfg.Epoch,
		}
	}
	if err := ValidateMembership(members); err != nil {
		return nil, err
	}
	if cfg.WorldSize > cfg.Limits.MaxWorldSize {
		return nil, fmt.Errorf("%w: world size %d exceeds limit %d", errs.ErrInvalidDistributedID, cfg.WorldSize, cfg.Limits.MaxWorldSize)
	}
	if cfg.Workers[cfg.Rank] != cfg.Self {
		return nil, fmt.Errorf("%w: self %q does not match worker at rank %d (%q)", errs.ErrInvalidDistributedID, cfg.Self, cfg.Rank, cfg.Workers[cfg.Rank])
	}
	peers := make([]uint32, 0, cfg.WorldSize-1)
	for rank := uint32(0); rank < cfg.WorldSize; rank++ {
		if rank != cfg.Rank {
			peers = append(peers, rank)
		}
	}
	// Dedupe intake: transport bersifat at-least-once, sehingga pesan
	// duplikat (pengiriman ulang identik) dibuang di nextMessage alih-alih
	// meracuni sequence kolektif.
	dedupe, _ := NewMessageDedupe(4096)
	return &NetworkCollectiveEngine{
		cfg:       cfg,
		transport: cfg.Transport,
		peerRanks: peers,
		nextSeq:   1,
		pending:   make(map[uint64][]*Message),
		dedupe:    dedupe,
	}, nil
}

// run mengeksekusi satu operasi kolektif secara serial dan ordered.
func (e *NetworkCollectiveEngine) run(ctx context.Context, fn func(context.Context, uint64) (*Tensor, error)) (*Tensor, error) {
	if e == nil {
		return nil, fmt.Errorf("%w: nil network collective engine", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}

	e.opMu.Lock()
	defer e.opMu.Unlock()
	if err := e.stateError(); err != nil {
		return nil, err
	}
	if e.nextSeq == 0 {
		return nil, fmt.Errorf("%w: collective sequence exhausted", errs.ErrInvalidState)
	}
	seq := e.nextSeq
	e.nextSeq++
	opCtx, cancel := context.WithTimeout(ctx, e.cfg.Limits.CollectiveTimeout)
	defer cancel()

	result, err := fn(opCtx, seq)
	if err != nil {
		e.markFailed(err)
		return nil, err
	}
	return result, nil
}

// saturatingPendingLimit menghitung (maxAhead+1)*maxTensorBytes dengan saturasi int64.
func saturatingPendingLimit(maxTensorBytes int64, maxAhead uint64) int64 {
	if maxTensorBytes <= 0 {
		return 0
	}
	multiplier := int64(maxAhead) + 1
	if multiplier <= 0 || maxTensorBytes > (1<<63-1)/multiplier {
		return 1<<63 - 1
	}
	return maxTensorBytes * multiplier
}

func (e *NetworkCollectiveEngine) takePending(seq uint64) *Message {
	e.recvMu.Lock()
	defer e.recvMu.Unlock()
	queued := e.pending[seq]
	if len(queued) == 0 {
		return nil
	}
	message := queued[0]
	if len(queued) == 1 {
		delete(e.pending, seq)
	} else {
		e.pending[seq] = queued[1:]
	}
	e.pendingBytes -= int64(len(message.Payload))
	if e.pendingBytes < 0 {
		e.pendingBytes = 0
	}
	return message
}

// nextMessage mengambil pesan untuk sequence yang diminta. Pesan dari operasi
// berikutnya dalam jendela lookahead terbatas disimpan karena rank/peer lain
// dapat maju lebih cepat. Sequence di luar jendela ditolak agar buffer tetap bounded.
func (e *NetworkCollectiveEngine) nextMessage(ctx context.Context, seq uint64) (*Message, error) {
	if message := e.takePending(seq); message != nil {
		return message, nil
	}
	for {
		message, err := e.transport.Recv(ctx)
		if err != nil {
			return nil, err
		}
		// Buang duplikat identik (sequence, op, kind, chunk) dari pengirim
		// yang sama: transport at-least-once boleh mengirim ulang, dan
		// duplikat tidak boleh dihitung sebagai kontribusi kedua.
		if header, _, derr := decodeCollectivePayload(message.Payload); derr == nil {
			if !e.dedupe.MarkMessage(message.WorkerID, message.Sequence, header.Op, header.Kind, header.ChunkIndex) {
				continue
			}
		}
		switch {
		case message.Sequence < seq:
			return nil, fmt.Errorf("%w: collective got stale sequence %d, want %d", errs.ErrInvalidSerialization, message.Sequence, seq)
		case message.Sequence == seq:
			return message, nil
		default:
			maxAhead := uint64(e.cfg.WorldSize) * 4
			if maxAhead < 16 {
				maxAhead = 16
			}
			if seq < ^uint64(0)-maxAhead && message.Sequence > seq+maxAhead {
				return nil, fmt.Errorf("%w: collective sequence %d is ahead of %d", errs.ErrInvalidSerialization, message.Sequence, seq)
			}
			// Buffer masa depan dibatasi byte-nya: maksimal satu tensor penuh
			// per sequence dalam jendela lookahead. Tanpa batas ini peer yang
			// maju cepat (atau payload tak terdekode yang melewati dedupe)
			// dapat menumbuhkan memori tertahan tanpa batas.
			payloadBytes := int64(len(message.Payload))
			pendingLimit := saturatingPendingLimit(e.cfg.Limits.MaxTensorBytes, maxAhead)
			e.recvMu.Lock()
			if e.pendingBytes+payloadBytes > pendingLimit {
				e.recvMu.Unlock()
				return nil, fmt.Errorf("%w: collective pending buffer exceeds %d bytes", errs.ErrResourceExhausted, pendingLimit)
			}
			e.pending[message.Sequence] = append(e.pending[message.Sequence], message)
			e.pendingBytes += payloadBytes
			e.recvMu.Unlock()
		}
	}
}

func (e *NetworkCollectiveEngine) stateError() error {
	e.stateMu.Lock()
	defer e.stateMu.Unlock()
	return e.failed
}

func (e *NetworkCollectiveEngine) markFailed(err error) {
	if err == nil {
		return
	}
	e.stateMu.Lock()
	defer e.stateMu.Unlock()
	if e.failed == nil {
		e.failed = fmt.Errorf("network collective engine: %w", err)
	}
}

func (e *NetworkCollectiveEngine) validateTensor(tensor *Tensor) error {
	if tensor == nil {
		return fmt.Errorf("%w: nil collective tensor", errs.ErrInvalidArgument)
	}
	if int64(len(tensor.Data)) > e.cfg.Limits.MaxTensorBytes {
		return &ResourceLimitError{Limit: "tensor_bytes", Actual: int64(len(tensor.Data)), Allowed: e.cfg.Limits.MaxTensorBytes}
	}
	if len(tensor.Shape) != 1 {
		return fmt.Errorf("%w: network collectives only support 1-D tensors", errs.ErrInvalidArgument)
	}
	_, elementSize, err := collectiveDType(tensor.DType)
	if err != nil {
		return err
	}
	if tensor.Shape[0] < 0 || len(tensor.Data)%elementSize != 0 {
		return fmt.Errorf("%w: tensor data length %d is not valid for dtype %q", errs.ErrInvalidArgument, len(tensor.Data), tensor.DType)
	}
	elements := int64(len(tensor.Data) / elementSize)
	if tensor.Shape[0] != elements {
		return fmt.Errorf("%w: tensor shape %v does not match %d elements", errs.ErrInvalidArgument, tensor.Shape, elements)
	}
	if elements > e.cfg.Limits.MaxTensorElements {
		return &ResourceLimitError{Limit: "tensor_elements", Actual: elements, Allowed: e.cfg.Limits.MaxTensorElements}
	}
	return nil
}

func (e *NetworkCollectiveEngine) requireReducible(tensor *Tensor) (uint8, int, error) {
	code, size, err := collectiveDType(tensor.DType)
	if err != nil {
		return 0, 0, err
	}
	if code == collectiveDTypeRaw {
		return 0, 0, fmt.Errorf("%w: dtype %q is not supported for reduction", errs.ErrInvalidArgument, tensor.DType)
	}
	return code, size, nil
}

func collectiveDType(name string) (uint8, int, error) {
	switch name {
	case "float32":
		return collectiveDTypeFloat32, 4, nil
	case "float64":
		return collectiveDTypeFloat64, 8, nil
	case "raw", "uint8":
		return collectiveDTypeRaw, 1, nil
	default:
		return 0, 0, fmt.Errorf("%w: unsupported collective dtype %q", errs.ErrInvalidArgument, name)
	}
}

func collectiveDTypeName(code uint8) (string, error) {
	switch code {
	case collectiveDTypeFloat32:
		return "float32", nil
	case collectiveDTypeFloat64:
		return "float64", nil
	case collectiveDTypeRaw:
		return "uint8", nil
	default:
		return "", fmt.Errorf("%w: unknown collective dtype %d", errs.ErrInvalidSerialization, code)
	}
}

func (e *NetworkCollectiveEngine) chunkSize() int {
	size := int64(collectiveChunkBytes)
	if max := e.cfg.Limits.MaxMessageSize - collectiveHeaderBytes; max < size {
		size = max
	}
	if max := int64(MaxMessageSize - collectiveHeaderBytes); max < size {
		size = max
	}
	if size < 1 {
		size = 1
	}
	return int(size)
}

func (e *NetworkCollectiveEngine) sendToPeers(ctx context.Context, seq uint64, op CollectiveType, tensor *Tensor) error {
	code, _, err := collectiveDType(tensor.DType)
	if err != nil {
		return err
	}
	for rank := uint32(0); rank < e.cfg.WorldSize; rank++ {
		if rank == e.cfg.Rank {
			continue
		}
		if err := e.sendTensor(ctx, seq, op, e.cfg.Workers[rank], tensor, code); err != nil {
			return err
		}
	}
	return nil
}

func (e *NetworkCollectiveEngine) sendTensor(ctx context.Context, seq uint64, op CollectiveType, target WorkerID, tensor *Tensor, dtype uint8) error {
	data := tensor.Data
	chunkSize := e.chunkSize()
	chunkCount := 0
	if len(data) > 0 {
		chunkCount = (len(data) + chunkSize - 1) / chunkSize
	}
	if chunkCount > maxCollectiveChunks {
		return &ResourceLimitError{Limit: "collective_chunks", Actual: int64(chunkCount), Allowed: maxCollectiveChunks}
	}
	if chunkCount == 0 {
		header := collectiveWireHeader{Op: op, Kind: collectiveMessageData, TotalBytes: 0, DType: dtype}
		return e.transport.Send(ctx, target, e.message(seq, encodeCollectivePayload(header, nil)))
	}
	for index := 0; index < chunkCount; index++ {
		start := index * chunkSize
		end := start + chunkSize
		if end > len(data) {
			end = len(data)
		}
		header := collectiveWireHeader{
			Op:         op,
			Kind:       collectiveMessageData,
			ChunkIndex: uint16(index),
			ChunkCount: uint16(chunkCount),
			TotalBytes: uint32(len(data)),
			DType:      dtype,
			ChunkSize:  uint32(chunkSize),
		}
		if err := e.transport.Send(ctx, target, e.message(seq, encodeCollectivePayload(header, data[start:end]))); err != nil {
			return err
		}
	}
	return nil
}

func (e *NetworkCollectiveEngine) sendAck(ctx context.Context, seq uint64, op CollectiveType, target WorkerID, dtype uint8) error {
	header := collectiveWireHeader{Op: op, Kind: collectiveMessageAck, DType: dtype}
	return e.transport.Send(ctx, target, e.message(seq, encodeCollectivePayload(header, nil)))
}

func (e *NetworkCollectiveEngine) message(seq uint64, payload []byte) *Message {
	return &Message{
		Version:   1,
		Type:      MsgTypeCollective,
		RunID:     e.cfg.RunID,
		WorkerID:  e.cfg.Self,
		Rank:      e.cfg.Rank,
		Epoch:     e.cfg.Epoch,
		Sequence:  seq,
		Timestamp: time.Now(),
		Payload:   payload,
	}
}

func (e *NetworkCollectiveEngine) validateMessage(msg *Message) error {
	if msg == nil {
		return fmt.Errorf("%w: nil collective message", errs.ErrInvalidDistributedID)
	}
	if err := msg.Validate(); err != nil {
		return err
	}
	if msg.Type != MsgTypeCollective {
		return fmt.Errorf("%w: unexpected message type %s", errs.ErrInvalidDistributedID, msg.Type)
	}
	if string(msg.RunID) != string(e.cfg.RunID) || msg.Epoch != e.cfg.Epoch {
		return fmt.Errorf("%w: collective run or epoch mismatch", errs.ErrInvalidDistributedID)
	}
	if msg.Rank >= e.cfg.WorldSize {
		return fmt.Errorf("%w: rank %d outside world size %d", errs.ErrInvalidDistributedID, msg.Rank, e.cfg.WorldSize)
	}
	if e.cfg.Workers[msg.Rank] != msg.WorkerID {
		return fmt.Errorf("%w: worker %q does not own rank %d", errs.ErrInvalidDistributedID, msg.WorkerID, msg.Rank)
	}
	if msg.Sequence == 0 {
		return fmt.Errorf("%w: collective sequence must be positive", errs.ErrInvalidDistributedID)
	}
	return nil
}
