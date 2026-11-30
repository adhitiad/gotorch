package distributed

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

const maxShardInt64 = int64(^uint64(0) >> 1)

// ShardLayout menentukan pemetaan elemen global ke rank.
type ShardLayout uint8

const (
	// ShardLayoutContiguous memetakan blok elemen berurutan ke setiap rank.
	ShardLayoutContiguous ShardLayout = iota + 1
	// ShardLayoutInterleaved memetakan elemen secara round-robin ke setiap rank.
	ShardLayoutInterleaved
)

// String mengembalikan nama kanonik layout.
func (l ShardLayout) String() string {
	switch l {
	case ShardLayoutContiguous:
		return "contiguous"
	case ShardLayoutInterleaved:
		return "interleaved"
	default:
		return fmt.Sprintf("shard_layout(%d)", uint8(l))
	}
}

// ParseShardLayout menguraikan nama kanonik layout.
func ParseShardLayout(name string) (ShardLayout, error) {
	switch name {
	case ShardLayoutContiguous.String():
		return ShardLayoutContiguous, nil
	case ShardLayoutInterleaved.String():
		return ShardLayoutInterleaved, nil
	default:
		return 0, fmt.Errorf("%w: unknown shard layout %q", errs.ErrInvalidArgument, name)
	}
}

// Validate memeriksa apakah layout didukung.
func (l ShardLayout) Validate() error {
	switch l {
	case ShardLayoutContiguous, ShardLayoutInterleaved:
		return nil
	default:
		return fmt.Errorf("%w: unsupported shard layout %d", errs.ErrInvalidArgument, uint8(l))
	}
}

// ShardRange adalah rentang indeks global yang dimiliki satu rank.
// Untuk layout contiguous, Stride selalu 1. Untuk layout interleaved,
// Stride sama dengan world size.
type ShardRange struct {
	Offset int64 `json:"offset"`
	Length int64 `json:"length"`
	Stride int64 `json:"stride"`
}

// ShardRanges menghitung pemetaan deterministik untuk seluruh rank.
func ShardRanges(layout ShardLayout, worldSize uint32, total int64) ([]ShardRange, error) {
	if err := layout.Validate(); err != nil {
		return nil, err
	}
	if worldSize == 0 {
		return nil, fmt.Errorf("%w: world size must be positive", errs.ErrInvalidArgument)
	}
	maxWorldSize := DefaultResourceLimits().MaxWorldSize
	if worldSize > maxWorldSize {
		return nil, &ResourceLimitError{
			Limit:   "world_size",
			Actual:  int64(worldSize),
			Allowed: int64(maxWorldSize),
		}
	}
	if total < 0 {
		return nil, fmt.Errorf("%w: total elements must be non-negative", errs.ErrInvalidArgument)
	}

	ranges := make([]ShardRange, worldSize)
	base := total / int64(worldSize)
	remainder := total % int64(worldSize)
	stride := int64(1)
	if layout == ShardLayoutInterleaved {
		stride = int64(worldSize)
	}

	offset := int64(0)
	for rank := uint32(0); rank < worldSize; rank++ {
		length := base
		if int64(rank) < remainder {
			length++
		}
		if layout == ShardLayoutContiguous {
			ranges[rank] = ShardRange{Offset: offset, Length: length, Stride: 1}
			offset += length
		} else {
			ranges[rank] = ShardRange{Offset: int64(rank), Length: length, Stride: stride}
		}
	}
	return ranges, nil
}

// ShardedStateConfig mengonfigurasi state sharded untuk satu rank.
type ShardedStateConfig struct {
	WorldSize         uint32      `json:"world_size"`
	Rank              uint32      `json:"rank"`
	Layout            ShardLayout `json:"layout"`
	MaxGatherElements int64       `json:"max_gather_elements"`
}

// DefaultShardedStateConfig mengembalikan konfigurasi contiguous dengan batas gather 1 juta elemen.
func DefaultShardedStateConfig(worldSize, rank uint32) ShardedStateConfig {
	return ShardedStateConfig{
		WorldSize:         worldSize,
		Rank:              rank,
		Layout:            ShardLayoutContiguous,
		MaxGatherElements: 1 << 20,
	}
}

// Validate memeriksa identitas rank, layout, dan batas gather.
func (c ShardedStateConfig) Validate() error {
	if c.WorldSize == 0 {
		return fmt.Errorf("%w: world size must be positive", errs.ErrInvalidArgument)
	}
	if c.WorldSize > DefaultResourceLimits().MaxWorldSize {
		return &ResourceLimitError{
			Limit:   "world_size",
			Actual:  int64(c.WorldSize),
			Allowed: int64(DefaultResourceLimits().MaxWorldSize),
		}
	}
	if c.Rank >= c.WorldSize {
		return fmt.Errorf("%w: rank %d must be less than world size %d", errs.ErrInvalidArgument, c.Rank, c.WorldSize)
	}
	if err := c.Layout.Validate(); err != nil {
		return err
	}
	if c.MaxGatherElements <= 0 {
		return fmt.Errorf("%w: max gather elements must be positive", errs.ErrInvalidArgument)
	}
	if int64(c.WorldSize) > maxShardInt64/c.MaxGatherElements {
		return fmt.Errorf("%w: world size multiplied by gather bound overflows", errs.ErrInvalidArgument)
	}
	return nil
}

// ShardRecoveryLimits mendokumentasikan jaminan pemulihan eksperimen ini.
// Semua opsi yang menandakan kemampuan di luar cakupan harus bernilai false.
type ShardRecoveryLimits struct {
	ElasticWorldResize   bool  `json:"elastic_world_resize"`
	MissingShardRecovery bool  `json:"missing_shard_recovery"`
	Replication          bool  `json:"replication"`
	MaxGatheredElements  int64 `json:"max_gathered_elements"`
}

// DefaultShardRecoveryLimits mengembalikan batas pemulihan yang didukung.
func DefaultShardRecoveryLimits(maxGatheredElements int64) ShardRecoveryLimits {
	return ShardRecoveryLimits{MaxGatheredElements: maxGatheredElements}
}

// Validate menolak klaim kemampuan pemulihan yang belum diimplementasikan.
func (l ShardRecoveryLimits) Validate() error {
	if l.ElasticWorldResize || l.MissingShardRecovery || l.Replication {
		return fmt.Errorf("%w: elastic resize, missing-shard recovery and replication are not supported", errs.ErrUnsupportedOperation)
	}
	if l.MaxGatheredElements <= 0 {
		return fmt.Errorf("%w: max gathered elements must be positive", errs.ErrInvalidArgument)
	}
	return nil
}

// ShardedStateVector adalah pasangan state parameter dan optimizer milik satu rank.
type ShardedStateVector struct {
	Parameters []float32
	Optimizer  []float32
}

func cloneVector(v ShardedStateVector) ShardedStateVector {
	return ShardedStateVector{
		Parameters: append([]float32(nil), v.Parameters...),
		Optimizer:  append([]float32(nil), v.Optimizer...),
	}
}

func sameVector(a, b ShardedStateVector) bool {
	if len(a.Parameters) != len(b.Parameters) || len(a.Optimizer) != len(b.Optimizer) {
		return false
	}
	for i := range a.Parameters {
		if a.Parameters[i] != b.Parameters[i] {
			return false
		}
	}
	for i := range a.Optimizer {
		if a.Optimizer[i] != b.Optimizer[i] {
			return false
		}
	}
	return true
}
