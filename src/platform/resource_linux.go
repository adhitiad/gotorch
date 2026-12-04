//go:build linux

package platform

import (
	"fmt"
	"path/filepath"
	"runtime"

	"github.com/adhitiad/gotorch/src/errs"
	"golang.org/x/sys/unix"
)

func detectResources(diskPath string) (ResourceSnapshot, error) {
	var si unix.Sysinfo_t
	if err := unix.Sysinfo(&si); err != nil {
		return ResourceSnapshot{}, fmt.Errorf("%w: sysinfo: %v", errs.ErrInvalidState, err)
	}
	abs, err := filepath.Abs(diskPath)
	if err != nil {
		abs = diskPath
	}
	var st unix.Statfs_t
	if err := unix.Statfs(abs, &st); err != nil {
		return ResourceSnapshot{}, fmt.Errorf("%w: statfs: %v", errs.ErrInvalidState, err)
	}
	unit := uint64(si.Unit)
	if unit == 0 {
		unit = 1
	}
	return ResourceSnapshot{
		CPULogicalCores: runtime.NumCPU(),
		RAMTotalBytes:   int64(uint64(si.Totalram) * unit),
		RAMFreeBytes:    int64(uint64(si.Freeram) * unit),
		DiskFreeBytes:   int64(uint64(st.Bavail) * uint64(st.Bsize)),
	}, nil
}
