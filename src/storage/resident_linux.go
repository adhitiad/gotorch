//go:build linux

package storage

import (
	"fmt"
	"os"

	"github.com/adhitiad/gotorch/src/errs"
)

// ResidentBytes mengembalikan RSS proses saat ini (best-effort) dari /proc/self/statm.
func ResidentBytes() (int64, error) {
	b, err := os.ReadFile("/proc/self/statm")
	if err != nil {
		return 0, fmt.Errorf("%w: resident bytes: %v", errs.ErrUnsupportedBackend, err)
	}
	// fields: size resident shared text lib data dt
	var size, resident int64
	if _, err := fmt.Sscanf(string(b), "%d %d", &size, &resident); err != nil {
		return 0, fmt.Errorf("%w: resident bytes parse: %v", errs.ErrInvalidState, err)
	}
	page := int64(os.Getpagesize())
	if resident < 0 || page <= 0 || resident > (1<<63-1)/page {
		return 0, fmt.Errorf("%w: resident bytes overflow", errs.ErrInvalidState)
	}
	_ = size
	return resident * page, nil
}
