package profiler

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
)

type poolStatsSource interface {
	Stats() memory.PoolStats
}

// PoolSource mengubah memory.Pool menjadi MemorySnapshot untuk profiler.
type PoolSource struct {
	pool poolStatsSource
}

// NewPoolSource membuat sumber snapshot dari pool. Pool bisa berupa nil typed;
// Stats pada pool tersebut mengembalikan statistik kosong.
func NewPoolSource(pool poolStatsSource) (*PoolSource, error) {
	if pool == nil {
		return nil, fmt.Errorf("%w: nil memory pool", errs.ErrInvalidArgument)
	}
	return &PoolSource{pool: pool}, nil
}

// Snapshot mengambil statistik aktif dari pool.
func (s *PoolSource) Snapshot() MemorySnapshot {
	if s == nil || s.pool == nil {
		return MemorySnapshot{}
	}
	stats := s.pool.Stats()
	return MemorySnapshot{
		ActiveBytes:   stats.ActiveBytes,
		PeakBytes:     stats.PeakBytes,
		ActiveBuffers: stats.ActiveBuffers,
	}
}
