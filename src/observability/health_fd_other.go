//go:build !linux

package observability

// CollectFileDescriptors melaporkan tidak tersedia pada platform
// non-Linux: Windows tidak mengekspos hitungan file descriptor yang
// sebanding melalui API standar yang aman, dan angka tebakan dilarang
// oleh kontrak snapshot.
func CollectFileDescriptors() FDInfo {
	return FDInfo{Available: false}
}
