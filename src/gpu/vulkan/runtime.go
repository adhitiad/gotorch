package vulkan

import (
	"context"
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/gpu"
	"github.com/adhitiad/gotorch/src/gpu/shader"
)

// ComputeRuntime adalah implementasi gpu.Runtime di atas Vulkan fisik. Ia
// hanya mengeksekusi pada perangkat nyata ketika backend fisik aktif
// (Windows+gotorch_vulkan); pada stub ia menolak dengan ErrUnsupportedBackend.
type ComputeRuntime struct {
	mu      sync.Mutex
	backend nativeBackend
	device  accelerator.Device
	closed  bool
}

var _ gpu.Runtime = (*ComputeRuntime)(nil)

// NewComputeRuntime menginisialisasi runtime Vulkan untuk device eksplisit.
// ctx menghambat proses inisialisasi. Mengembalikan error eksplisit jika
// backend fisik tidak tersedia atau tidak ada perangkat compute.
func NewComputeRuntime(ctx context.Context, device accelerator.Device) (*ComputeRuntime, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := device.Validate(); err != nil {
		return nil, err
	}
	if device.Kind != accelerator.DeviceKindGPU {
		return nil, fmt.Errorf("%w: vulkan runtime requires GPU device, got %s", errs.ErrInvalidArgument, device.Kind)
	}
	backend := newNativeBackend()
	if err := backend.Init(ctx); err != nil {
		return nil, err
	}
	return &ComputeRuntime{backend: backend, device: device}, nil
}

// Name mengidentifikasi backend runtime.
func (r *ComputeRuntime) Name() string { return BackendName }

// Discover mengembalikan descriptor perangkat Vulkan terpilih beserta
// capability yang dideklarasikan.
func (r *ComputeRuntime) Discover(ctx context.Context) ([]accelerator.Descriptor, error) {
	if err := r.checkOpen(); err != nil {
		return nil, err
	}
	return []accelerator.Descriptor{{Device: r.device, Capabilities: r.capabilities()}}, nil
}

func (r *ComputeRuntime) capabilities() accelerator.Capabilities {
	// Subset float32 mendukung matmul; tidak mengklaim fp16/bf16/int/conv.
	return accelerator.Capabilities(accelerator.CapabilityMatrixMultiply)
}

// Capabilities mengembalikan capability perangkat.
func (r *ComputeRuntime) Capabilities(ctx context.Context, device accelerator.Device) (accelerator.Capabilities, error) {
	if err := r.checkOpen(); err != nil {
		return 0, err
	}
	if !device.Equal(r.device) {
		return 0, fmt.Errorf("%w: device %s bukan device runtime %s", errs.ErrInvalidArgument, device, r.device)
	}
	return r.capabilities(), nil
}

// Allocate mengalokasikan buffer device Vulkan host-visible coherent.
func (r *ComputeRuntime) Allocate(ctx context.Context, device accelerator.Device, bytes int64) (gpu.DeviceBuffer, error) {
	if err := r.checkOpen(); err != nil {
		return nil, err
	}
	if !device.Equal(r.device) {
		return nil, fmt.Errorf("%w: device %s bukan device runtime %s", errs.ErrInvalidArgument, device, r.device)
	}
	nb, err := r.backend.AllocBuffer(ctx, bytes)
	if err != nil {
		return nil, err
	}
	return newVulkanDeviceBuffer(r.backend, nb, r.device), nil
}

// Free membebaskan buffer device.
func (r *ComputeRuntime) Free(ctx context.Context, buffer gpu.DeviceBuffer) error {
	if err := r.checkOpen(); err != nil {
		return err
	}
	if buffer == nil {
		return fmt.Errorf("%w: nil buffer", errs.ErrInvalidArgument)
	}
	return buffer.Close()
}

// CopyH2D menyalin bytes host ke buffer device. Backend menangani sinkronisasi
// dan (untuk GPU diskrit) staging via vkCmdCopyBuffer.
func (r *ComputeRuntime) CopyH2D(ctx context.Context, dst gpu.DeviceBuffer, src []byte) error {
	if err := r.checkOpen(); err != nil {
		return err
	}
	nb, err := toNative(dst)
	if err != nil {
		return err
	}
	return r.backend.bufferWriteRange(ctx, nb, 0, src)
}

// CopyD2H menyalin bytes buffer device ke host secara sinkron. Backend
// menangani sinkronisasi dan (untuk GPU diskrit) staging via vkCmdCopyBuffer.
func (r *ComputeRuntime) CopyD2H(ctx context.Context, dst []byte, src gpu.DeviceBuffer) error {
	if err := r.checkOpen(); err != nil {
		return err
	}
	nb, err := toNative(src)
	if err != nil {
		return err
	}
	_, err = r.backend.bufferReadRange(ctx, nb, 0, dst)
	return err
}

// NewStream membuat stream (queue) eksekusi.
func (r *ComputeRuntime) NewStream(ctx context.Context, device accelerator.Device) (gpu.Stream, error) {
	if err := r.checkOpen(); err != nil {
		return nil, err
	}
	return &vulkanStream{runtime: r}, nil
}

// NewEvent membuat event sinkronisasi.
func (r *ComputeRuntime) NewEvent(ctx context.Context, device accelerator.Device) (gpu.Event, error) {
	if err := r.checkOpen(); err != nil {
		return nil, err
	}
	return &vulkanEvent{runtime: r}, nil
}

// Synchronize menunggu seluruh pekerjaan device selesai.
func (r *ComputeRuntime) Synchronize(ctx context.Context, device accelerator.Device) error {
	if err := r.checkOpen(); err != nil {
		return err
	}
	return r.backend.Synchronize(ctx)
}

// LaunchElementwise menjalankan kernel elementwise biner/unary float32 pada
// array datar berukuran n.
func (r *ComputeRuntime) LaunchElementwise(ctx context.Context, stream gpu.Stream, op string, dt dtype.DType, a, b, out gpu.DeviceBuffer, n int64) error {
	if err := r.checkOpen(); err != nil {
		return err
	}
	if err := requireFloat32(dt); err != nil {
		return err
	}
	sop, ok := shader.ParseOp(op)
	if !ok {
		return fmt.Errorf("%w: op elementwise %q", errs.ErrUnsupportedOperation, op)
	}
	shape := []int64{n}
	name := "lw_" + op
	var (
		k        shader.Kernel
		err      error
		bindings []*nativeBuffer
	)
	switch {
	case sop.IsElementwiseBinary():
		if b == nil {
			return fmt.Errorf("%w: op %q memerlukan dua input", errs.ErrInvalidArgument, op)
		}
		k, err = shader.NewElementwiseKernel(name, sop, shape, shape, shape)
		if err == nil {
			bindings, err = r.resolveBindings([]gpu.DeviceBuffer{a, b, out}, k)
		}
	case sop.IsElementwiseUnary():
		k, err = shader.NewUnaryKernel(name, sop, shape, shape)
		if err == nil {
			bindings, err = r.resolveBindings([]gpu.DeviceBuffer{a, out}, k)
		}
	default:
		return fmt.Errorf("%w: op %q bukan elementwise", errs.ErrUnsupportedOperation, op)
	}
	if err != nil {
		return err
	}
	return r.run(ctx, k, bindings)
}

// LaunchReduce menjalankan kernel reduksi penuh (sum/mean) float32.
func (r *ComputeRuntime) LaunchReduce(ctx context.Context, stream gpu.Stream, op string, dt dtype.DType, in, out gpu.DeviceBuffer, n int64) error {
	if err := r.checkOpen(); err != nil {
		return err
	}
	if err := requireFloat32(dt); err != nil {
		return err
	}
	sop, ok := shader.ParseOp(op)
	if !ok || !sop.IsReduction() {
		return fmt.Errorf("%w: op reduksi %q", errs.ErrUnsupportedOperation, op)
	}
	k, err := shader.NewReduceKernel("lr_"+op, sop, []int64{n}, []int64{})
	if err != nil {
		return err
	}
	bindings, err := r.resolveBindings([]gpu.DeviceBuffer{in, out}, k)
	if err != nil {
		return err
	}
	return r.run(ctx, k, bindings)
}

// LaunchMatMul menjalankan kernel matmul rank-2 float32 (m,k)x(k,n)->(m,n).
func (r *ComputeRuntime) LaunchMatMul(ctx context.Context, stream gpu.Stream, dt dtype.DType, a, b, out gpu.DeviceBuffer, m, n, k int64) error {
	if err := r.checkOpen(); err != nil {
		return err
	}
	if err := requireFloat32(dt); err != nil {
		return err
	}
	kern, err := shader.NewMatMulKernel("lmm", []int64{m, k}, []int64{k, n}, []int64{m, n})
	if err != nil {
		return err
	}
	bindings, err := r.resolveBindings([]gpu.DeviceBuffer{a, b, out}, kern)
	if err != nil {
		return err
	}
	return r.run(ctx, kern, bindings)
}

// Close melepaskan seluruh resource runtime.
func (r *ComputeRuntime) Close() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed || r.backend == nil {
		return nil
	}
	r.closed = true
	r.backend.Destroy()
	return nil
}

func (r *ComputeRuntime) checkOpen() error {
	r.mu.Lock()
	closed := r.closed
	r.mu.Unlock()
	if closed || r.backend == nil {
		return fmt.Errorf("%w: runtime sudah ditutup", errs.ErrInvalidState)
	}
	return nil
}

// resolveBindings mengonversi DeviceBuffer menjadi nativeBuffer sesuai urutan
// binding kernel dan memvalidasi ukuran tiap buffer.
func (r *ComputeRuntime) resolveBindings(bufs []gpu.DeviceBuffer, k shader.Kernel) ([]*nativeBuffer, error) {
	if len(bufs) != len(k.Bindings) {
		return nil, fmt.Errorf("%w: %d buffer untuk %d binding", errs.ErrInvalidArgument, len(bufs), len(k.Bindings))
	}
	out := make([]*nativeBuffer, len(bufs))
	for i, buf := range bufs {
		nb, err := toNative(buf)
		if err != nil {
			return nil, err
		}
		need, err := k.BindingBytes(i)
		if err != nil {
			return nil, fmt.Errorf("binding %d: %w", i, err)
		}
		if nb.Size < need {
			return nil, fmt.Errorf("%w: binding %d buffer %d byte kurang dari %d", errs.ErrOutOfBounds, i, nb.Size, need)
		}
		out[i] = nb
	}
	return out, nil
}

// run mengompilasi kernel menjadi SPIR-V dan mengeksekusinya.
func (r *ComputeRuntime) run(ctx context.Context, k shader.Kernel, bindings []*nativeBuffer) error {
	spirv, err := shader.CompileSPIRV(k)
	if err != nil {
		return err
	}
	local := k.WorkgroupSize()
	groups, err := k.Dispatch()
	if err != nil {
		return err
	}
	return r.backend.RunCompute(ctx, spirv, local, groups, bindings)
}

func requireFloat32(dt dtype.DType) error {
	if dt != dtype.Float32 {
		return fmt.Errorf("%w: subset Vulkan mendukung float32, received %v", errs.ErrUnsupportedDType, dt)
	}
	return nil
}

func toNative(buf gpu.DeviceBuffer) (*nativeBuffer, error) {
	vb, ok := buf.(*VulkanDeviceBuffer)
	if !ok || vb == nil {
		return nil, fmt.Errorf("%w: buffer bukan VulkanDeviceBuffer aktif", errs.ErrInvalidArgument)
	}
	return vb.native()
}

// vulkanStream adalah handle queue; runtime bersifat sinkron per-dispatch.
type vulkanStream struct {
	runtime *ComputeRuntime
	mu      sync.Mutex
	closed  bool
}

func (s *vulkanStream) Synchronize(ctx context.Context) error {
	s.mu.Lock()
	closed := s.closed
	s.mu.Unlock()
	if closed {
		return fmt.Errorf("%w: stream sudah ditutup", errs.ErrInvalidState)
	}
	return s.runtime.backend.Synchronize(ctx)
}

func (s *vulkanStream) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.closed = true
	return nil
}

// vulkanEvent adalah handle sinkronisasi; Wait menunggu queue idle.
type vulkanEvent struct {
	runtime *ComputeRuntime
	mu      sync.Mutex
	closed  bool
}

func (e *vulkanEvent) Record(ctx context.Context, stream gpu.Stream) error { return nil }

func (e *vulkanEvent) Wait(ctx context.Context) error {
	e.mu.Lock()
	closed := e.closed
	e.mu.Unlock()
	if closed {
		return fmt.Errorf("%w: event sudah ditutup", errs.ErrInvalidState)
	}
	return e.runtime.backend.Synchronize(ctx)
}

func (e *vulkanEvent) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.closed = true
	return nil
}
