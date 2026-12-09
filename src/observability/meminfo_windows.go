//go:build windows

package observability

import (
	"unsafe"

	"golang.org/x/sys/windows"
)

// PROCESS_MEMORY_COUNTERS untuk psapi GetProcessMemoryInfo. Satu-satunya
// syscall tidak-aman di berkas ini, terkurung di sini dengan fallback
// unavailable eksplisit bila panggilan gagal.
type processMemoryCounters struct {
	cb                         uint32
	pageFaultCount             uint32
	peakWorkingSetSize         uintptr
	workingSetSize             uintptr
	quotaPeakPagedPoolUsage    uintptr
	quotaPagedPoolUsage        uintptr
	quotaPeakNonPagedPoolUsage uintptr
	quotaNonPagedPoolUsage     uintptr
	pagefileUsage              uintptr
	peakPagefileUsage          uintptr
}

var procGetProcessMemoryInfo = windows.NewLazySystemDLL("psapi.dll").NewProc("GetProcessMemoryInfo")

// collectProcessMemoryPlatform membaca working set proses saat ini
// (resident set) via psapi. Ukuran virtual proses tidak diekspos oleh
// API ini dan dilaporkan tidak tersedia secara eksplisit.
func collectProcessMemory() (rssBytes, virtualBytes int64, rssOK, virtualOK bool) {
	var counters processMemoryCounters
	counters.cb = uint32(unsafe.Sizeof(counters))
	handle, err := windows.GetCurrentProcess()
	if err != nil {
		return 0, 0, false, false
	}
	r1, _, _ := procGetProcessMemoryInfo.Call(
		uintptr(handle),
		uintptr(unsafe.Pointer(&counters)),
		uintptr(unsafe.Sizeof(counters)),
	)
	if r1 == 0 {
		return 0, 0, false, false
	}
	return int64(counters.workingSetSize), 0, true, false
}
