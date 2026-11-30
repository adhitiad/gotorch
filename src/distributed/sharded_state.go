package distributed

import (
	"context"
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// ShardedStateManager mengelola shard parameter/optimizer dan gather lokal.
// Implementasi ini adalah jalur referensi in-process; peer shard harus
// dipublikasikan eksplisit melalui SetPeerShard atau Restore.
type ShardedStateManager struct {
	mu      sync.Mutex
	config  ShardedStateConfig
	version uint64
	shards  map[uint32]ShardedStateVector
}

// NewShardedStateManager membuat manager dengan konfigurasi tervalidasi.
func NewShardedStateManager(config ShardedStateConfig) (*ShardedStateManager, error) {
	if err := config.Validate(); err != nil {
		return nil, err
	}
	return &ShardedStateManager{
		config: config,
		shards: make(map[uint32]ShardedStateVector, config.WorldSize),
	}, nil
}

// Config mengembalikan salinan konfigurasi.
func (m *ShardedStateManager) Config() ShardedStateConfig {
	if m == nil {
		return ShardedStateConfig{}
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.config
}

// Version mengembalikan nomor versi state yang berubah saat shard dipublikasikan.
func (m *ShardedStateManager) Version() uint64 {
	if m == nil {
		return 0
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.version
}

// Shard membagi state global secara deterministik dan menyimpan bagian rank lokal.
func (m *ShardedStateManager) Shard(parameters, optimizer []float32) error {
	if m == nil {
		return fmt.Errorf("%w: nil sharded state manager", errs.ErrInvalidArgument)
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	if err := m.checkBound(int64(len(parameters)), "parameters"); err != nil {
		return err
	}
	if err := m.checkBound(int64(len(optimizer)), "optimizer"); err != nil {
		return err
	}

	paramRanges, err := ShardRanges(m.config.Layout, m.config.WorldSize, int64(len(parameters)))
	if err != nil {
		return err
	}
	optimizerRanges, err := ShardRanges(m.config.Layout, m.config.WorldSize, int64(len(optimizer)))
	if err != nil {
		return err
	}

	rank := m.config.Rank
	local := ShardedStateVector{
		Parameters: selectShard(parameters, paramRanges[rank]),
		Optimizer:  selectShard(optimizer, optimizerRanges[rank]),
	}
	m.shards[rank] = local
	m.version++
	return nil
}

func (m *ShardedStateManager) checkBound(total int64, name string) error {
	if total > m.config.MaxGatherElements {
		return &ResourceLimitError{
			Limit:   "gathered_" + name,
			Actual:  total,
			Allowed: m.config.MaxGatherElements,
		}
	}
	return nil
}

func selectShard(values []float32, r ShardRange) []float32 {
	shard := make([]float32, 0, r.Length)
	for i := int64(0); i < r.Length; i++ {
		index := r.Offset + i*r.Stride
		if index < 0 || index >= int64(len(values)) {
			return nil
		}
		shard = append(shard, values[index])
	}
	return shard
}

// LocalShards mengembalikan salinan shard rank lokal.
func (m *ShardedStateManager) LocalShards() ShardedStateVector {
	if m == nil {
		return ShardedStateVector{}
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	return cloneVector(m.shards[m.config.Rank])
}

// SetPeerShard menyimpan shard rank lain. Pengulangan pesan dengan payload yang
// sama tidak mengubah versi; payload yang berbeda untuk rank yang sama ditolak.
func (m *ShardedStateManager) SetPeerShard(rank uint32, shards ShardedStateVector) error {
	if m == nil {
		return fmt.Errorf("%w: nil sharded state manager", errs.ErrInvalidArgument)
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	if rank >= m.config.WorldSize {
		return fmt.Errorf("%w: peer rank %d must be less than world size %d", errs.ErrInvalidArgument, rank, m.config.WorldSize)
	}
	next := cloneVector(shards)
	if existing, ok := m.shards[rank]; ok {
		if sameVector(existing, next) {
			return nil
		}
		return fmt.Errorf("%w: conflicting shard for rank %d", errs.ErrInvalidState, rank)
	}
	m.shards[rank] = next
	m.version++
	return nil
}

// Gather menyusun kembali state global dari semua rank dengan batas memori yang
// ditentukan konfigurasi. Operasi ini bersifat idempoten dan tidak mengubah state.
func (m *ShardedStateManager) Gather(ctx context.Context) (ShardedStateVector, error) {
	if m == nil {
		return ShardedStateVector{}, fmt.Errorf("%w: nil sharded state manager", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return ShardedStateVector{}, context.Canceled
	}
	if err := ctx.Err(); err != nil {
		return ShardedStateVector{}, err
	}

	m.mu.Lock()
	defer m.mu.Unlock()

	ordered := make([]ShardedStateVector, m.config.WorldSize)
	for rank := uint32(0); rank < m.config.WorldSize; rank++ {
		shard, ok := m.shards[rank]
		if !ok {
			return ShardedStateVector{}, fmt.Errorf("%w: missing shard for rank %d", errs.ErrInvalidState, rank)
		}
		ordered[rank] = shard
	}
	if err := ctx.Err(); err != nil {
		return ShardedStateVector{}, err
	}

	paramLengths := make([]int64, len(ordered))
	optimizerLengths := make([]int64, len(ordered))
	for i, shard := range ordered {
		paramLengths[i] = int64(len(shard.Parameters))
		optimizerLengths[i] = int64(len(shard.Optimizer))
	}
	totalParams, err := inferTotalElements(paramLengths)
	if err != nil {
		return ShardedStateVector{}, fmt.Errorf("infer parameter total: %w", err)
	}
	totalOptimizer, err := inferTotalElements(optimizerLengths)
	if err != nil {
		return ShardedStateVector{}, fmt.Errorf("infer optimizer total: %w", err)
	}
	if err := m.checkBound(totalParams, "parameters"); err != nil {
		return ShardedStateVector{}, err
	}
	if err := m.checkBound(totalOptimizer, "optimizer"); err != nil {
		return ShardedStateVector{}, err
	}
	if err := ctx.Err(); err != nil {
		return ShardedStateVector{}, err
	}

	paramRanges, err := ShardRanges(m.config.Layout, m.config.WorldSize, totalParams)
	if err != nil {
		return ShardedStateVector{}, err
	}
	optimizerRanges, err := ShardRanges(m.config.Layout, m.config.WorldSize, totalOptimizer)
	if err != nil {
		return ShardedStateVector{}, err
	}

	result := ShardedStateVector{
		Parameters: make([]float32, totalParams),
		Optimizer:  make([]float32, totalOptimizer),
	}
	for rank, shard := range ordered {
		if int64(len(shard.Parameters)) != paramRanges[rank].Length ||
			int64(len(shard.Optimizer)) != optimizerRanges[rank].Length {
			return ShardedStateVector{}, fmt.Errorf("%w: shard length mismatch for rank %d", errs.ErrInvalidState, rank)
		}
		writeShard(result.Parameters, shard.Parameters, paramRanges[rank])
		writeShard(result.Optimizer, shard.Optimizer, optimizerRanges[rank])
	}
	return result, nil
}

func writeShard(dst, shard []float32, r ShardRange) {
	for i, value := range shard {
		dst[r.Offset+int64(i)*r.Stride] = value
	}
}

func inferTotalElements(lengths []int64) (int64, error) {
	if len(lengths) == 0 {
		return 0, fmt.Errorf("%w: empty shard list", errs.ErrInvalidArgument)
	}
	minLength, maxLength := lengths[0], lengths[0]
	for _, length := range lengths {
		if length < minLength {
			minLength = length
		}
		if length > maxLength {
			maxLength = length
		}
	}
	if maxLength-minLength > 1 {
		return 0, fmt.Errorf("%w: inconsistent shard lengths", errs.ErrInvalidState)
	}
	remainder := int64(0)
	if maxLength > minLength {
		for _, length := range lengths {
			if length == maxLength {
				remainder++
			}
		}
	}
	for i, length := range lengths {
		want := minLength
		if int64(i) < remainder {
			want = maxLength
		}
		if length != want {
			return 0, fmt.Errorf("%w: rank %d has unexpected shard length", errs.ErrInvalidState, i)
		}
	}
	if int64(len(lengths)) > (maxShardInt64-remainder)/int64(len(lengths)) {
		return 0, fmt.Errorf("%w: shard total overflows", errs.ErrInvalidArgument)
	}
	return minLength*int64(len(lengths)) + remainder, nil
}

// Restore memuat seluruh shard dari checkpoint yang sudah divalidasi.
func (m *ShardedStateManager) Restore(ctx context.Context, shards map[uint32]ShardedStateVector) error {
	if m == nil {
		return fmt.Errorf("%w: nil sharded state manager", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return context.Canceled
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if uint32(len(shards)) != m.config.WorldSize {
		return fmt.Errorf("%w: got %d shards for world size %d", errs.ErrInvalidState, len(shards), m.config.WorldSize)
	}

	paramLengths := make([]int64, m.config.WorldSize)
	optimizerLengths := make([]int64, m.config.WorldSize)
	for rank := uint32(0); rank < m.config.WorldSize; rank++ {
		shard, ok := shards[rank]
		if !ok {
			return fmt.Errorf("%w: missing shard for rank %d", errs.ErrInvalidState, rank)
		}
		paramLengths[rank] = int64(len(shard.Parameters))
		optimizerLengths[rank] = int64(len(shard.Optimizer))
	}
	totalParams, err := inferTotalElements(paramLengths)
	if err != nil {
		return err
	}
	totalOptimizer, err := inferTotalElements(optimizerLengths)
	if err != nil {
		return err
	}
	if err := m.checkBound(totalParams, "parameters"); err != nil {
		return err
	}
	if err := m.checkBound(totalOptimizer, "optimizer"); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	next := make(map[uint32]ShardedStateVector, m.config.WorldSize)
	for rank, shard := range shards {
		next[rank] = cloneVector(shard)
	}
	m.shards = next
	m.version++
	return nil
}

// RecoveryLimits mengembalikan jaminan pemulihan yang didukung implementasi ini.
func (m *ShardedStateManager) RecoveryLimits() ShardRecoveryLimits {
	if m == nil {
		return ShardRecoveryLimits{}
	}
	return DefaultShardRecoveryLimits(m.Config().MaxGatherElements)
}
