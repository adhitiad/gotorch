package distributed

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// NetworkedShardedState adalah jalur eksekusi jaringan untuk state yang
// di-shard: setiap rank hanya menyimpan potongan parameter/optimizer
// menurut ShardRanges, dan rekonstruksi/ reduksi gradien berjalan lewat
// CollectiveExecutor (all-gather terbata dan reduce-scatter berpadded).
//
// Ini adalah komponen state-sharding yang dapat dieksekusi, bukan trainer
// FSDP penuh: tidak ada all-gather otomatis per forward module dan tidak
// ada penghematan memori parameter penuh di sisi pemanggil. Pemakai
// mematerialisasi state penuh secara eksplisit lewat AllGather dalam
// batas MaxGatherElements, dan shard gradien lewat ReduceScatterGrads.
// Shard tak seimbang ditangani dengan padding nol ke panjang shard
// maksimum (kolektif mengharuskan ukuran sama antar-rank); elemen padding
// tidak pernah lolos ke hasil melalui pemetaan rentang.
type NetworkedShardedState struct {
	engine            CollectiveExecutor
	rank              uint32
	worldSize         uint32
	layout            ShardLayout
	maxGatherElements int64
	topology          *Topology
}

// NewNetworkedShardedState membuat state sharded jaringan untuk satu rank.
// Engine wajib non-nil; bila engine melaporkan identitas rank/world-nya,
// keduanya harus cocok dengan parameter rank/worldSize.
func NewNetworkedShardedState(engine CollectiveExecutor, rank, worldSize uint32, layout ShardLayout, maxGatherElements int64) (*NetworkedShardedState, error) {
	if engine == nil {
		return nil, fmt.Errorf("%w: nil collective executor", errs.ErrInvalidArgument)
	}
	config := ShardedStateConfig{
		WorldSize:         worldSize,
		Rank:              rank,
		Layout:            layout,
		MaxGatherElements: maxGatherElements,
	}
	if err := config.Validate(); err != nil {
		return nil, err
	}
	if identity, ok := engine.(collectiveIdentity); ok {
		if identity.WorldSize() != worldSize || identity.Rank() != rank {
			return nil, fmt.Errorf("%w: collective engine identity (rank %d world %d) does not match sharded state (rank %d world %d)",
				errs.ErrInvalidDistributedID, identity.Rank(), identity.WorldSize(), rank, worldSize)
		}
	}
	return &NetworkedShardedState{
		engine: engine, rank: rank, worldSize: worldSize,
		layout: layout, maxGatherElements: maxGatherElements,
	}, nil
}

// NewNetworkedShardedStateWithTopology seperti NewNetworkedShardedState
// tetapi world size diambil dari topologi dan rank divalidasi terdaftar di
// dalamnya (kendala penempatan): topologi yang tidak valid atau rank yang
// absen ditolak sebelum kolektif apa pun berjalan.
func NewNetworkedShardedStateWithTopology(engine CollectiveExecutor, topology *Topology, rank uint32, layout ShardLayout, maxGatherElements int64) (*NetworkedShardedState, error) {
	if err := ValidateTopology(topology); err != nil {
		return nil, err
	}
	if _, err := topology.RankIdentityForRank(rank); err != nil {
		return nil, err
	}
	state, err := NewNetworkedShardedState(engine, rank, topology.WorldSize, layout, maxGatherElements)
	if err != nil {
		return nil, err
	}
	state.topology = topology
	return state, nil
}

// Rank mengembalikan rank pemilik shard ini.
func (s *NetworkedShardedState) Rank() uint32 {
	if s == nil {
		return 0
	}
	return s.rank
}

// WorldSize mengembalikan world size state sharded ini.
func (s *NetworkedShardedState) WorldSize() uint32 {
	if s == nil {
		return 0
	}
	return s.worldSize
}

// Layout mengembalikan layout sharding yang dipakai.
func (s *NetworkedShardedState) Layout() ShardLayout {
	if s == nil {
		return 0
	}
	return s.layout
}

// Topology mengembalikan topologi penempatan yang terikat, atau nil bila
// state dibuat tanpa topologi.
func (s *NetworkedShardedState) Topology() *Topology {
	if s == nil {
		return nil
	}
	return s.topology
}

func (s *NetworkedShardedState) ranges(total int64) ([]ShardRange, error) {
	return ShardRanges(s.layout, s.worldSize, total)
}

func (s *NetworkedShardedState) checkGatherBound(total int64) error {
	if total > s.maxGatherElements {
		return &ResourceLimitError{
			Limit:   "gathered_elements",
			Actual:  total,
			Allowed: s.maxGatherElements,
		}
	}
	return nil
}

func maxShardLength(ranges []ShardRange) int64 {
	var longest int64
	for _, r := range ranges {
		if r.Length > longest {
			longest = r.Length
		}
	}
	return longest
}

// LocalShard mengembalikan potongan milik rank ini dari vektor global
// sepanjang total. Salinan baru dikembalikan.
func (s *NetworkedShardedState) LocalShard(values []float32, total int64) ([]float32, error) {
	if s == nil {
		return nil, fmt.Errorf("%w: nil networked sharded state", errs.ErrInvalidArgument)
	}
	if int64(len(values)) != total {
		return nil, fmt.Errorf("%w: values length %d does not match total %d", errs.ErrInvalidArgument, len(values), total)
	}
	ranges, err := s.ranges(total)
	if err != nil {
		return nil, err
	}
	return selectShard(values, ranges[s.rank]), nil
}

// AllGather mengumpulkan shard semua rank menjadi vektor global sepanjang
// total. localShard harus persis sama dengan panjang shard rank ini
// menurut layout. Total melebihi batas gather ditolak sebelum kolektif
// berjalan.
func (s *NetworkedShardedState) AllGather(ctx context.Context, total int64, localShard []float32) ([]float32, error) {
	if s == nil {
		return nil, fmt.Errorf("%w: nil networked sharded state", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, context.Canceled
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := s.checkGatherBound(total); err != nil {
		return nil, err
	}
	ranges, err := s.ranges(total)
	if err != nil {
		return nil, err
	}
	own := ranges[s.rank]
	if int64(len(localShard)) != own.Length {
		return nil, fmt.Errorf("%w: local shard length %d does not match rank %d shard length %d",
			errs.ErrInvalidState, len(localShard), s.rank, own.Length)
	}

	maxLen := maxShardLength(ranges)
	padded := make([]float32, maxLen)
	copy(padded, localShard)
	result, err := s.engine.AllGather(ctx, &Tensor{
		Data:  float32sToBytes(padded),
		DType: "float32",
		Shape: []int64{maxLen},
	})
	if err != nil {
		return nil, err
	}
	if result == nil || result.DType != "float32" || int64(len(result.Data)) != maxLen*4*int64(s.worldSize) {
		return nil, fmt.Errorf("%w: all-gather returned an inconsistent payload", errs.ErrInvalidState)
	}
	gathered := bytesToFloat32s(result.Data)
	full := make([]float32, total)
	for rank, r := range ranges {
		segment := gathered[int64(rank)*maxLen : int64(rank)*maxLen+r.Length]
		writeShard(full, segment, r)
	}
	return full, nil
}

// ReduceScatterGrads menjumlahkan gradien penuh semua rank lalu
// mengembalikan shard milik rank ini dari jumlah tersebut. fullGrads harus
// sepanjang total. Padding ke segmen sama panjang dilakukan internal;
// hasil adalah jumlah (bukan rata-rata) — pemanggil membagi sendiri bila
// perlu rata-rata dunia/sampel.
func (s *NetworkedShardedState) ReduceScatterGrads(ctx context.Context, total int64, fullGrads []float32) ([]float32, error) {
	if s == nil {
		return nil, fmt.Errorf("%w: nil networked sharded state", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, context.Canceled
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if int64(len(fullGrads)) != total {
		return nil, fmt.Errorf("%w: gradients length %d does not match total %d", errs.ErrInvalidArgument, len(fullGrads), total)
	}
	if err := s.checkGatherBound(total); err != nil {
		return nil, err
	}
	ranges, err := s.ranges(total)
	if err != nil {
		return nil, err
	}
	maxLen := maxShardLength(ranges)
	padded := make([]float32, maxLen*int64(s.worldSize))
	for rank, r := range ranges {
		for i := int64(0); i < r.Length; i++ {
			padded[int64(rank)*maxLen+i] = fullGrads[r.Offset+i*r.Stride]
		}
	}
	result, err := s.engine.ReduceScatter(ctx, &Tensor{
		Data:  float32sToBytes(padded),
		DType: "float32",
		Shape: []int64{int64(len(padded))},
	})
	if err != nil {
		return nil, err
	}
	if result == nil || result.DType != "float32" || int64(len(result.Data)) != maxLen*4 {
		return nil, fmt.Errorf("%w: reduce-scatter returned an inconsistent payload", errs.ErrInvalidState)
	}
	segment := bytesToFloat32s(result.Data)
	own := ranges[s.rank]
	out := make([]float32, own.Length)
	copy(out, segment[:own.Length])
	return out, nil
}

// SaveCheckpoint menulis shard lokal kedua vektor global (parameter dan
// optimizer) melalui CheckpointManager dengan manifest versi 1 di
// direktori manager. Total parameter/optimizer diambil dari panjang
// vektor masukan penuh.
func (s *NetworkedShardedState) SaveCheckpoint(manager *CheckpointManager, batch int64, fullParams, fullOptimizer []float32, runID RunID, epoch, membershipEpoch uint64, metadata map[string]string) error {
	if s == nil {
		return fmt.Errorf("%w: nil networked sharded state", errs.ErrInvalidArgument)
	}
	if manager == nil {
		return fmt.Errorf("%w: nil checkpoint manager", errs.ErrInvalidArgument)
	}
	localParams, err := s.LocalShard(fullParams, int64(len(fullParams)))
	if err != nil {
		return err
	}
	localOptimizer, err := s.LocalShard(fullOptimizer, int64(len(fullOptimizer)))
	if err != nil {
		return err
	}
	return manager.SaveWithManifest(CheckpointWriteRequest{
		Batch:           batch,
		ModelParams:     localParams,
		OptimizerParams: localOptimizer,
		RunID:           runID,
		Epoch:           epoch,
		MembershipEpoch: membershipEpoch,
		Metadata:        metadata,
		DType:           dtype.Float32,
		Sharding: CheckpointSharding{
			Strategy:               s.layout,
			TotalParameters:        int64(len(fullParams)),
			TotalOptimizerElements: int64(len(fullOptimizer)),
		},
		RecoveryLimits: DefaultShardRecoveryLimits(s.maxGatherElements),
	})
}

// LoadAllShards memuat shard semua rank dari direktori checkpoint bersama
// untuk satu batch dan memvalidasi konsistensi lintas-rank manifest (run,
// world, layout, dan kedua total elemen harus sama di semua rank) serta
// kelengkapan himpunan rank. Ini adalah primitif recovery koordinator:
// setelah crash, koordinator baru memuat semua shard lalu
// ShardedStateManager.Restore menyusun ulang state global. Checkpoint yang
// korup di rank mana pun menggagalkan seluruh pemuatan secara eksplisit
// (tidak ada pemulihan parsial diam-diam).
func LoadAllShards(managers map[uint32]*CheckpointManager, batch int64, resumeFor func(rank uint32) ResumeContext) (map[uint32]ShardedStateVector, error) {
	if len(managers) == 0 {
		return nil, fmt.Errorf("%w: no checkpoint managers", errs.ErrInvalidArgument)
	}
	if resumeFor == nil {
		return nil, fmt.Errorf("%w: nil resume context factory", errs.ErrInvalidArgument)
	}
	shards := make(map[uint32]ShardedStateVector, len(managers))
	var reference *CheckpointManifest
	for rank, manager := range managers {
		if manager == nil {
			return nil, fmt.Errorf("%w: nil checkpoint manager for rank %d", errs.ErrInvalidArgument, rank)
		}
		checkpoint, manifest, err := manager.LoadForResume(batch, resumeFor(rank))
		if err != nil {
			return nil, fmt.Errorf("load shard rank %d: %w", rank, err)
		}
		if reference == nil {
			reference = manifest
		} else if manifest.RunID != reference.RunID || manifest.WorldSize != reference.WorldSize ||
			manifest.ShardingStrategy != reference.ShardingStrategy ||
			manifest.TotalParameters != reference.TotalParameters ||
			manifest.TotalOptimizerElements != reference.TotalOptimizerElements {
			return nil, fmt.Errorf("%w: shard manifests disagree across ranks (rank %d)", errs.ErrInvalidState, rank)
		}
		shards[rank] = ShardedStateVector{
			Parameters: append([]float32(nil), checkpoint.ModelParams...),
			Optimizer:  append([]float32(nil), checkpoint.OptimizerParams...),
		}
	}
	for rank := uint32(0); rank < reference.WorldSize; rank++ {
		if _, ok := shards[rank]; !ok {
			return nil, fmt.Errorf("%w: missing shard checkpoint for rank %d", errs.ErrInvalidState, rank)
		}
	}
	return shards, nil
}

// LoadShardCheckpoint memuat shard lokal dari checkpoint batch yang sama
// dengan validasi manifest penuh (identitas, layout, dan panjang shard
// dicocokkan oleh CheckpointManager.LoadForResume).
func (s *NetworkedShardedState) LoadShardCheckpoint(manager *CheckpointManager, batch int64, resume ResumeContext) (params, optimizer []float32, err error) {
	if s == nil {
		return nil, nil, fmt.Errorf("%w: nil networked sharded state", errs.ErrInvalidArgument)
	}
	if manager == nil {
		return nil, nil, fmt.Errorf("%w: nil checkpoint manager", errs.ErrInvalidArgument)
	}
	checkpoint, _, err := manager.LoadForResume(batch, resume)
	if err != nil {
		return nil, nil, err
	}
	params = append([]float32(nil), checkpoint.ModelParams...)
	optimizer = append([]float32(nil), checkpoint.OptimizerParams...)
	return params, optimizer, nil
}
