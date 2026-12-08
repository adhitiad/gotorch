//go:build windows

package storage

import "github.com/adhitiad/gotorch/src/errs"

// ResidentBytes mengembalikan RSS proses saat ini (best-effort).
// Tidak didukung sebagai invariant portabel pada implementasi ini.
func ResidentBytes() (int64, error) {
	return 0, errs.ErrUnsupportedBackend
}
