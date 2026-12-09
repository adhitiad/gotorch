//go:build linux

package observability

import (
	"os"
	"strconv"
	"strings"
)

// collectProcessMemoryPlatform membaca /proc/self/statm: field pertama
// adalah ukuran virtual proses dan field kedua adalah resident set,
// keduanya dalam halaman memori. Keduanya terukur pada Linux.
func collectProcessMemory() (rssBytes, virtualBytes int64, rssOK, virtualOK bool) {
	data, err := os.ReadFile("/proc/self/statm")
	if err != nil {
		return 0, 0, false, false
	}
	fields := strings.Fields(string(data))
	if len(fields) < 2 {
		return 0, 0, false, false
	}
	page := int64(os.Getpagesize())
	virtualPages, err1 := strconv.ParseInt(fields[0], 10, 64)
	residentPages, err2 := strconv.ParseInt(fields[1], 10, 64)
	if err1 != nil || err2 != nil || virtualPages < 0 || residentPages < 0 {
		return 0, 0, false, false
	}
	return residentPages * page, virtualPages * page, true, true
}
