//go:build windows

package interop

import "os"

// currentUmask pada Windows tidak ada konsep umask yang berlaku
// untuk izin POSIX; kembalikan default umum 022 sehingga mode
// default berkas artefak adalah 0644.
func currentUmask() os.FileMode {
	return 0o022
}
