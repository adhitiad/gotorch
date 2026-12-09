//go:build !linux && !windows

package observability

// collectProcessMemoryPlatform tidak tersedia pada platform ini;
// kolektor melaporkan RSS dan ukuran virtual sebagai unavailable
// secara eksplisit daripada menebak.
func collectProcessMemory() (rssBytes, virtualBytes int64, rssOK, virtualOK bool) {
	return 0, 0, false, false
}
