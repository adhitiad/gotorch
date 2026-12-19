//go:build linux || darwin

package hybrid

import (
	"fmt"

	"golang.org/x/sys/unix"
)

// pinnedRegion adalah region host page-locked yang dialokasikan langsung dari
// OS, sehingga alamat virtualnya tidak berpindah selama belum dilepas.
type pinnedRegion struct {
	data []byte
}

func osPageSize() int64 { return int64(unix.Getpagesize()) }

func allocatePinnedRegion(size int64) (*pinnedRegion, error) {
	if size <= 0 || size > int64(int(^uint(0)>>1)) {
		return nil, fmt.Errorf("pinned region size %d is out of range", size)
	}
	data, err := unix.Mmap(-1, 0, int(size), unix.PROT_READ|unix.PROT_WRITE, unix.MAP_PRIVATE|unix.MAP_ANON)
	if err != nil {
		return nil, fmt.Errorf("pinned mmap %d bytes: %w", size, err)
	}
	if err := unix.Mlock(data); err != nil {
		_ = unix.Munmap(data)
		return nil, fmt.Errorf("pinned mlock %d bytes: %w", size, err)
	}
	return &pinnedRegion{data: data}, nil
}

func (r *pinnedRegion) release() error {
	if r == nil || r.data == nil {
		return nil
	}
	data := r.data
	r.data = nil
	unlockErr := unix.Munlock(data)
	unmapErr := unix.Munmap(data)
	if unlockErr != nil && unmapErr != nil {
		return fmt.Errorf("pinned munlock: %v; pinned munmap: %w", unlockErr, unmapErr)
	}
	if unlockErr != nil {
		return fmt.Errorf("pinned munlock: %w", unlockErr)
	}
	if unmapErr != nil {
		return fmt.Errorf("pinned munmap: %w", unmapErr)
	}
	return nil
}
