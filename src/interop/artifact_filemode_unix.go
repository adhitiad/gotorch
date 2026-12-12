//go:build unix

package interop

import (
	"os"
	"syscall"
)

// currentUmask mengembalikan umask proses saat ini (unix). Dibaca
// dengan menukar sementara ke 0 lalu mengembalikannya; panggilan
// ini singkat dan hanya dipakai saat menulis berkas artefak.
func currentUmask() os.FileMode {
	mask := syscall.Umask(0)
	syscall.Umask(mask)
	return os.FileMode(mask)
}
