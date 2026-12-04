//go:build windows

package platform

import (
	"fmt"
	"path/filepath"
	"runtime"
	"syscall"
	"unsafe"

	"github.com/adhitiad/gotorch/src/errs"
	"golang.org/x/sys/windows"
)

var (
	modkernel32              = syscall.NewLazyDLL("kernel32.dll")
	procGlobalMemoryStatusEx = modkernel32.NewProc("GlobalMemoryStatusEx")
)

type memoryStatusEx struct {
	Length               uint32
	MemoryLoad           uint32
	TotalPhys            uint64
	AvailPhys            uint64
	TotalPageFile        uint64
	AvailPageFile        uint64
	TotalVirtual         uint64
	AvailVirtual         uint64
	AvailExtendedVirtual uint64
}

func detectResources(diskPath string) (ResourceSnapshot, error) {
	var mem memoryStatusEx
	mem.Length = uint32(unsafe.Sizeof(mem))
	r, _, e := procGlobalMemoryStatusEx.Call(uintptr(unsafe.Pointer(&mem)))
	if r == 0 {
		if e != nil && e != syscall.Errno(0) {
			return ResourceSnapshot{}, fmt.Errorf("%w: GlobalMemoryStatusEx: %v", errs.ErrInvalidState, e)
		}
		return ResourceSnapshot{}, fmt.Errorf("%w: GlobalMemoryStatusEx failed", errs.ErrInvalidState)
	}
	abs, err := filepath.Abs(diskPath)
	if err != nil {
		abs = diskPath
	}
	var freeBytesAvailable, totalBytes, totalFreeBytes uint64
	p, err := windows.UTF16PtrFromString(abs)
	if err != nil {
		return ResourceSnapshot{}, fmt.Errorf("%w: disk path: %v", errs.ErrInvalidArgument, err)
	}
	if err := windows.GetDiskFreeSpaceEx(p, &freeBytesAvailable, &totalBytes, &totalFreeBytes); err != nil {
		return ResourceSnapshot{}, fmt.Errorf("%w: GetDiskFreeSpaceEx: %v", errs.ErrInvalidState, err)
	}
	_ = totalBytes
	_ = totalFreeBytes
	return ResourceSnapshot{
		CPULogicalCores: runtime.NumCPU(),
		RAMTotalBytes:   int64(mem.TotalPhys),
		RAMFreeBytes:    int64(mem.AvailPhys),
		DiskFreeBytes:   int64(freeBytesAvailable),
	}, nil
}
