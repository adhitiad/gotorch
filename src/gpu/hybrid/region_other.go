//go:build !windows && !linux && !darwin

package hybrid

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// pinnedRegion tidak tersedia pada platform tanpa dukungan page locking.
type pinnedRegion struct{}

func osPageSize() int64 { return 4096 }

func allocatePinnedRegion(size int64) (*pinnedRegion, error) {
	return nil, fmt.Errorf("%w: pinned memory page locking is unsupported on this platform", errs.ErrUnsupportedPlatform)
}

func (r *pinnedRegion) release() error { return nil }
