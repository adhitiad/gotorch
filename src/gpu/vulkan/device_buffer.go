package vulkan

import (
	"context"
	"fmt"
	"io"
	"sync"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/gpu"
	"github.com/adhitiad/gotorch/src/storage"
)

// vulkanBufferAlloc adalah alokasi buffer device yang dibagi antar handle
// hasil Retain. refs menghitung handle aktif; resource Vulkan dilepas tepat
// saat refs mencapai nol.
type vulkanBufferAlloc struct {
	mu      sync.Mutex
	backend nativeBackend
	nb      *nativeBuffer
	refs    int
}

// dropRef melepas satu referensi; pada drop terakhir membebaskan buffer Vulkan
// setelah device idle.
func (a *vulkanBufferAlloc) dropRef() error {
	a.mu.Lock()
	a.refs--
	last := a.refs <= 0
	nb := a.nb
	if last {
		a.nb = nil
	}
	backend := a.backend
	a.mu.Unlock()
	if !last {
		return nil
	}
	backend.FreeBuffer(nil, nb)
	return nil
}

// VulkanDeviceBuffer adalah handle buffer device Vulkan yang memenuhi
// gpu.DeviceBuffer dan storage.Storage. Data backing berupa memori device-local
// + staging (GPU diskrit) atau host-visible coherent ter-map (GPU unified);
// akses host happens-after eksekusi device tersinkronisasi (runtime menunggu
// fence sebelum kembali dari Launch/transfer).
type VulkanDeviceBuffer struct {
	alloc  *vulkanBufferAlloc
	device accelerator.Device
	mu     sync.Mutex
	closed bool
}

var (
	_ gpu.DeviceBuffer = (*VulkanDeviceBuffer)(nil)
	_ storage.Storage  = (*VulkanDeviceBuffer)(nil)
	_ io.ReaderAt      = (*VulkanDeviceBuffer)(nil)
	_ io.WriterAt      = (*VulkanDeviceBuffer)(nil)
)

func newVulkanDeviceBuffer(backend nativeBackend, nb *nativeBuffer, device accelerator.Device) *VulkanDeviceBuffer {
	return &VulkanDeviceBuffer{
		alloc:  &vulkanBufferAlloc{backend: backend, nb: nb, refs: 1},
		device: device,
	}
}

// Bytes mengembalikan jumlah byte buffer device.
func (b *VulkanDeviceBuffer) Bytes() int64 {
	if b == nil || b.alloc == nil {
		return 0
	}
	b.alloc.mu.Lock()
	defer b.alloc.mu.Unlock()
	if b.alloc.nb == nil {
		return 0
	}
	return b.alloc.nb.Size
}

// Device mengembalikan identitas device Vulkan buffer ini.
func (b *VulkanDeviceBuffer) Device() accelerator.Device {
	if b == nil {
		return accelerator.Device{}
	}
	return b.device
}

// Size mengembalikan ukuran buffer dalam byte (storage.Storage).
func (b *VulkanDeviceBuffer) Size() int64 { return b.Bytes() }

// ReadAt menyalin byte dari buffer device ke p. Untuk buffer device-local,
// data pertama disalin ke staging lewat vkCmdCopyBuffer; untuk buffer
// host-visible, dibaca langsung dari memori ter-map. Backend menangani
// sinkronisasi dan validasi batas.
func (b *VulkanDeviceBuffer) ReadAt(p []byte, off int64) (int, error) {
	nb, err := b.native()
	if err != nil {
		return 0, err
	}
	if off < 0 || off > nb.Size {
		return 0, errs.ErrOutOfBounds
	}
	if int64(len(p)) > nb.Size-off {
		p = p[:nb.Size-off]
	}
	if len(p) == 0 {
		return 0, nil
	}
	return b.alloc.backend.bufferReadRange(context.Background(), nb, off, p)
}

// WriteAt menyalin byte dari p ke buffer device pada offset off.
func (b *VulkanDeviceBuffer) WriteAt(p []byte, off int64) (int, error) {
	nb, err := b.native()
	if err != nil {
		return 0, err
	}
	if off < 0 || off > nb.Size {
		return 0, errs.ErrOutOfBounds
	}
	if int64(len(p)) > nb.Size-off {
		p = p[:nb.Size-off]
	}
	if len(p) == 0 {
		return 0, nil
	}
	if err := b.alloc.backend.bufferWriteRange(context.Background(), nb, off, p); err != nil {
		return 0, err
	}
	return len(p), nil
}

// Retain mengembalikan handle baru yang berbagi alokasi yang sama.
func (b *VulkanDeviceBuffer) Retain() (storage.Storage, error) {
	if b == nil {
		return nil, errs.ErrInvalidArgument
	}
	b.mu.Lock()
	closed := b.closed
	b.mu.Unlock()
	if closed {
		return nil, fmt.Errorf("%w: vulkan buffer is closed", errs.ErrInvalidState)
	}
	b.alloc.mu.Lock()
	if b.alloc.nb == nil {
		b.alloc.mu.Unlock()
		return nil, fmt.Errorf("%w: vulkan buffer is closed", errs.ErrInvalidState)
	}
	b.alloc.refs++
	b.alloc.mu.Unlock()
	return &VulkanDeviceBuffer{alloc: b.alloc, device: b.device}, nil
}

// Release melepas handle ini; resource Vulkan dilepas pada drop terakhir.
func (b *VulkanDeviceBuffer) Release() error { return b.drop() }

// Close melepas handle ini (gpu.DeviceBuffer); idempoten.
func (b *VulkanDeviceBuffer) Close() error { return b.drop() }

func (b *VulkanDeviceBuffer) drop() error {
	if b == nil {
		return errs.ErrInvalidArgument
	}
	b.mu.Lock()
	if b.closed {
		b.mu.Unlock()
		return nil
	}
	b.closed = true
	b.mu.Unlock()
	return b.alloc.dropRef()
}

// native mengembalikan buffer Vulkan mentah untuk dispatch, atau error jika
// handle closed/nil.
func (b *VulkanDeviceBuffer) native() (*nativeBuffer, error) {
	if b == nil {
		return nil, errs.ErrInvalidArgument
	}
	b.mu.Lock()
	closed := b.closed
	b.mu.Unlock()
	if closed {
		return nil, fmt.Errorf("%w: vulkan buffer is closed", errs.ErrInvalidState)
	}
	b.alloc.mu.Lock()
	defer b.alloc.mu.Unlock()
	if b.alloc.nb == nil {
		return nil, fmt.Errorf("%w: vulkan buffer is closed", errs.ErrInvalidState)
	}
	return b.alloc.nb, nil
}
