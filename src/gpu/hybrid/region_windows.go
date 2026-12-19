//go:build windows

package hybrid

import (
	"fmt"
	"unsafe"

	"golang.org/x/sys/windows"
)

// pinnedRegion adalah region host page-locked yang dialokasikan langsung dari
// OS, sehingga alamat virtualnya tidak berpindah selama belum dilepas.
type pinnedRegion struct {
	addr uintptr
	size int64
	data []byte
}

func osPageSize() int64 { return int64(windows.Getpagesize()) }

// uintptrToPointer mengubah uintptr hasil syscall menjadi pointer tanpa
// membiarkan uintptr hidup melewati pemanggilan lain.
func uintptrToPointer(p uintptr) unsafe.Pointer {
	return *(*unsafe.Pointer)(unsafe.Pointer(&p))
}

func allocatePinnedRegion(size int64) (*pinnedRegion, error) {
	if size <= 0 || size > int64(int(^uint(0)>>1)) {
		return nil, fmt.Errorf("pinned region size %d is out of range", size)
	}
	addr, err := windows.VirtualAlloc(0, uintptr(size), windows.MEM_COMMIT|windows.MEM_RESERVE, windows.PAGE_READWRITE)
	if err != nil {
		return nil, fmt.Errorf("pinned allocate %d bytes: %w", size, err)
	}
	if err := windows.VirtualLock(addr, uintptr(size)); err != nil {
		_ = windows.VirtualFree(addr, 0, windows.MEM_RELEASE)
		return nil, fmt.Errorf("pinned lock %d bytes: %w", size, err)
	}
	data := unsafe.Slice((*byte)(uintptrToPointer(addr)), int(size))
	return &pinnedRegion{addr: addr, size: size, data: data}, nil
}

func (r *pinnedRegion) release() error {
	if r == nil || r.addr == 0 {
		return nil
	}
	addr, size := r.addr, r.size
	r.addr, r.size, r.data = 0, 0, nil
	unlockErr := windows.VirtualUnlock(addr, uintptr(size))
	freeErr := windows.VirtualFree(addr, 0, windows.MEM_RELEASE)
	if unlockErr != nil && freeErr != nil {
		return fmt.Errorf("pinned unlock: %v; pinned free: %w", unlockErr, freeErr)
	}
	if unlockErr != nil {
		return fmt.Errorf("pinned unlock: %w", unlockErr)
	}
	if freeErr != nil {
		return fmt.Errorf("pinned free: %w", freeErr)
	}
	return nil
}
