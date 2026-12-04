//go:build !windows && !linux

package storage

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// MmapReadOnly tidak didukung pada OS ini.
func MmapReadOnly(string) (Storage, error) {
	return nil, fmt.Errorf("%w: mmap read-only not implemented for this OS", errs.ErrUnsupportedBackend)
}
