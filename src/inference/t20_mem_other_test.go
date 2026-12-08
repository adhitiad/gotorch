//go:build !windows

package inference

import (
	"os"
	"strconv"
	"strings"
)

func sampleProcessMemory() (rssBytes uint64, mappedBytes uint64) {
	b, err := os.ReadFile("/proc/self/statm")
	if err != nil {
		return 0, 0
	}
	fields := strings.Fields(string(b))
	if len(fields) < 2 {
		return 0, 0
	}
	page := uint64(os.Getpagesize())
	rssPages, _ := strconv.ParseUint(fields[1], 10, 64)
	virtPages, _ := strconv.ParseUint(fields[0], 10, 64)
	return rssPages * page, virtPages * page
}
