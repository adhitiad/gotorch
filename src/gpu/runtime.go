package gpu

import (
	"context"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/storage"
)

// Stream adalah handle antrian eksekusi device. Implementasi nyata memetakan ke
// CUDA stream, D3D12 command queue, Vulkan queue, atau OpenCL command queue.
type Stream interface {
	// Synchronize menunggu semua pekerjaan dalam stream selesai.
	Synchronize(ctx context.Context) error
	// Close melepaskan handle stream; tidak boleh membebaskan buffer device.
	Close() error
}

// Event adalah handle sinkronisasi device.
type Event interface {
	// Record merekam event pada stream.
	Record(ctx context.Context, stream Stream) error
	// Wait menunggu event selesai.
	Wait(ctx context.Context) error
	// Close melepaskan handle event.
	Close() error
}

// Runtime adalah kontrak eksekusi GPU fisik/vendor. Implementasi nyata memuat
// driver/SDK vendor dan mengeksekusi operasi pada perangkat nyata. Implementasi
// host-memory hanya untuk pengujian kontrak; jangan ditandai sebagai bukti
// eksekusi hardware fisik.
type Runtime interface {
	// Name mengembalikan nama backend runtime (mis. "cuda", "directml").
	Name() string
	// Discover melakukan discovery perangkat nyata dari runtime/vendor.
	Discover(ctx context.Context) ([]accelerator.Descriptor, error)
	// Capabilities mengembalikan capability perangkat nyata.
	Capabilities(ctx context.Context, device accelerator.Device) (accelerator.Capabilities, error)
	// Allocate mengalokasikan memori device nyata.
	Allocate(ctx context.Context, device accelerator.Device, bytes int64) (DeviceBuffer, error)
	// Free melepaskan memori device nyata.
	Free(ctx context.Context, buffer DeviceBuffer) error
	// CopyH2D menyalin bytes host ke device.
	CopyH2D(ctx context.Context, dst DeviceBuffer, src []byte) error
	// CopyD2H menyalin bytes device ke host.
	CopyD2H(ctx context.Context, dst []byte, src DeviceBuffer) error
	// NewStream membuat stream/queue eksekusi.
	NewStream(ctx context.Context, device accelerator.Device) (Stream, error)
	// NewEvent membuat event sinkronisasi.
	NewEvent(ctx context.Context, device accelerator.Device) (Event, error)
	// Synchronize menunggu semua pekerjaan pada device selesai.
	Synchronize(ctx context.Context, device accelerator.Device) error
	// LaunchElementwise menjalankan kernel elementwise pada device nyata.
	LaunchElementwise(ctx context.Context, stream Stream, op string, dt dtype.DType, a, b, out DeviceBuffer, n int64) error
	// LaunchReduce menjalankan kernel reduction pada device nyata.
	LaunchReduce(ctx context.Context, stream Stream, op string, dt dtype.DType, in, out DeviceBuffer, n int64) error
	// LaunchMatMul menjalankan kernel matmul pada device nyata.
	LaunchMatMul(ctx context.Context, stream Stream, dt dtype.DType, a, b, out DeviceBuffer, m, n, k int64) error
	// Close melepaskan resource runtime.
	Close() error
}

// DeviceBuffer adalah handle buffer device nyata. Data tidak boleh diasumsikan
// dapat diakses langsung dari host kecuali runtime secara eksplisit mendukungnya.
// Interface ini juga memenuhi storage.Storage agar dapat diikat ke compute.Argument.
type DeviceBuffer interface {
	storage.Storage
	Bytes() int64
	Device() accelerator.Device
	Close() error
}

// RuntimeConfig mengikat runtime nyata ke GPU backend.
type RuntimeConfig struct {
	Runtime Runtime
	Device  accelerator.Device
}
