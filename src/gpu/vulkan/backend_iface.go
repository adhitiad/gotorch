package vulkan

import "context"

// nativeBuffer adalah satu buffer device Vulkan. Terdapat dua mode backing:
//
//   - host-visible coherent (GPU terintegrasi/unified): Data adalah view byte
//     ter-map langsung di atas memori buffer; akses host = memcpy tanpa staging.
//   - device-local + staging (GPU diskrit): Buffer berada di memori device-local
//     (VRAM) yang tidak ter-map host. stagingBuf/stagingData adalah buffer
//     host-visible coherent yang menjadi perantara transfer host<->device lewat
//     vkCmdCopyBuffer. Data tetap nil pada mode ini.
type nativeBuffer struct {
	Buffer uintptr // VkBuffer (device-local atau host-visible)
	Memory uintptr // VkDeviceMemory untuk Buffer
	Data   []byte  // view host ter-map (len==Size) bila host-visible; nil bila device-local
	Size   int64

	deviceLocal bool    // true bila Buffer berada di memori device-local non-host-visible
	stagingBuf  uintptr // VkBuffer staging host-visible coherent (hanya saat deviceLocal)
	stagingMem  uintptr // VkDeviceMemory staging
	stagingData []byte  // view ter-map staging (len==Size)
}

// nativeBackend adalah kontrak operasi Vulkan level-rendah yang dibutuhkan
// runtime. Implementasi nyata hanya ada pada Windows+gotorch_vulkan; platform
// lain memakai stub yang menolak dengan ErrUnsupportedBackend secara eksplisit.
type nativeBackend interface {
	// Init memilih perangkat fisik dan membuat instance/device/queue/pool.
	Init(ctx context.Context) error
	// Props mengembalikan ringkasan perangkat terpilih.
	Props() deviceProps
	// AllocBuffer mengalokasikan buffer device. Pada GPU diskrit buffer berada
	// di device-local dengan staging host-visible; pada GPU unified buffer
	// host-visible coherent ter-map langsung.
	AllocBuffer(ctx context.Context, size int64) (*nativeBuffer, error)
	// FreeBuffer membebaskan buffer (dan staging) setelah device idle.
	FreeBuffer(ctx context.Context, buf *nativeBuffer)
	// RunCompute menyusun (dengan cache) dan mengeksekusi satu dispatch
	// compute, lalu menunggu penyelesaiannya sebelum kembali.
	RunCompute(ctx context.Context, spirv []byte, local, groups [3]uint32, bindings []*nativeBuffer) error
	// bufferWriteRange menyalin len(p) byte dari p ke buffer pada offset off
	// (host->device), menyelesaikan transfer sebelum kembali.
	bufferWriteRange(ctx context.Context, nb *nativeBuffer, off int64, p []byte) error
	// bufferReadRange menyalin buffer pada offset off ke p (device->host) dan
	// mengembalikan jumlah byte yang disalin; sinkron sebelum kembali.
	bufferReadRange(ctx context.Context, nb *nativeBuffer, off int64, p []byte) (int, error)
	// Synchronize menunggu seluruh pekerjaan device selesai.
	Synchronize(ctx context.Context) error
	// Destroy melepaskan seluruh resource Vulkan.
	Destroy()
}

// newNativeBackend dibuat oleh file implementasi platform (native_windows.go
// atau native_stub.go) sehingga paket tetap terkompilasi di semua
// platform/tag.
