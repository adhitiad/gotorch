//go:build linux

package observability

import (
	"io"
	"os"
)

// CollectFileDescriptors menghitung file descriptor proses dari
// /proc/self/fd pada Linux. Kegagalan apa pun melaporkan Available=false
// secara eksplisit; tidak ada angka tebakan.
func CollectFileDescriptors() FDInfo {
	dir, err := os.Open("/proc/self/fd")
	if err != nil {
		return FDInfo{Available: false}
	}
	defer dir.Close()
	var count int64
	for {
		names, err := dir.Readdirnames(256)
		count += int64(len(names))
		if err == io.EOF {
			break
		}
		if err != nil {
			return FDInfo{Available: false}
		}
	}
	return FDInfo{Available: true, Count: count}
}
