//go:build !windows && !linux

package storage

import "github.com/adhitiad/gotorch/src/errs"

// ResidentBytes tidak tersedia di platform ini.
func ResidentBytes() (int64, error) {
	return 0, errs.ErrUnsupportedBackend
}
