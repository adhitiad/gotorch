//go:build gotorch_gpu

package gpu_test

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/gpu"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

type fakeBuf struct {
	dev  accelerator.Device
	data []byte
}

func (b *fakeBuf) Bytes() int64               { return int64(len(b.data)) }
func (b *fakeBuf) Size() int64                { return int64(len(b.data)) }
func (b *fakeBuf) Device() accelerator.Device { return b.dev }
func (b *fakeBuf) Close() error               { return nil }
func (b *fakeBuf) ReadAt(p []byte, off int64) (int, error) {
	if off < 0 || off > int64(len(b.data)) {
		return 0, fmt.Errorf("out of bounds")
	}
	return copy(p, b.data[off:]), nil
}
func (b *fakeBuf) WriteAt(p []byte, off int64) (int, error) {
	if off < 0 || off > int64(len(b.data)) {
		return 0, fmt.Errorf("out of bounds")
	}
	return copy(b.data[off:], p), nil
}
func (b *fakeBuf) Retain() (storage.Storage, error) { return b, nil }
func (b *fakeBuf) Release() error                   { return nil }

type fakeStream struct{}

func (s *fakeStream) Synchronize(context.Context) error { return nil }
func (s *fakeStream) Close() error                      { return nil }

type fakeEvent struct{}

func (e *fakeEvent) Record(context.Context, gpu.Stream) error { return nil }
func (e *fakeEvent) Wait(context.Context) error               { return nil }
func (e *fakeEvent) Close() error                             { return nil }

type fakeRuntime struct{ dev accelerator.Device }

func (r *fakeRuntime) Name() string { return "fake-test-runtime" }
func (r *fakeRuntime) Discover(context.Context) ([]accelerator.Descriptor, error) {
	return []accelerator.Descriptor{{Device: r.dev}}, nil
}
func (r *fakeRuntime) Capabilities(context.Context, accelerator.Device) (accelerator.Capabilities, error) {
	return 0, nil
}
func (r *fakeRuntime) Allocate(_ context.Context, dev accelerator.Device, bytes int64) (gpu.DeviceBuffer, error) {
	return &fakeBuf{dev: dev, data: make([]byte, bytes)}, nil
}
func (r *fakeRuntime) Free(context.Context, gpu.DeviceBuffer) error { return nil }
func (r *fakeRuntime) CopyH2D(_ context.Context, dst gpu.DeviceBuffer, src []byte) error {
	d := dst.(*fakeBuf)
	copy(d.data, src)
	return nil
}
func (r *fakeRuntime) CopyD2H(_ context.Context, dst []byte, src gpu.DeviceBuffer) error {
	s := src.(*fakeBuf)
	copy(dst, s.data)
	return nil
}
func (r *fakeRuntime) NewStream(context.Context, accelerator.Device) (gpu.Stream, error) {
	return &fakeStream{}, nil
}
func (r *fakeRuntime) NewEvent(context.Context, accelerator.Device) (gpu.Event, error) {
	return &fakeEvent{}, nil
}
func (r *fakeRuntime) Synchronize(context.Context, accelerator.Device) error { return nil }
func (r *fakeRuntime) LaunchElementwise(_ context.Context, _ gpu.Stream, op string, dt dtype.DType, a, b, out gpu.DeviceBuffer, n int64) error {
	if dt != dtype.Float32 {
		return fmt.Errorf("unsupported dtype %s", dt)
	}
	ab, ob := a.(*fakeBuf), out.(*fakeBuf)
	var bb *fakeBuf
	if b != nil {
		bb = b.(*fakeBuf)
	}
	for i := int64(0); i < n; i++ {
		av := readF32(ab.data, i)
		var rv float32
		if bb != nil {
			bv := readF32(bb.data, i)
			switch op {
			case compute.OpAdd:
				rv = av + bv
			case compute.OpSub:
				rv = av - bv
			case compute.OpMul:
				rv = av * bv
			case compute.OpDiv:
				rv = av / bv
			default:
				return fmt.Errorf("unsupported op %s", op)
			}
		} else {
			switch op {
			case compute.OpNeg:
				rv = -av
			case compute.OpReLU:
				if av > 0 {
					rv = av
				}
			default:
				return fmt.Errorf("unsupported op %s", op)
			}
		}
		writeF32(ob.data, i, rv)
	}
	return nil
}
func (r *fakeRuntime) LaunchReduce(_ context.Context, _ gpu.Stream, op string, dt dtype.DType, in, out gpu.DeviceBuffer, n int64) error {
	if dt != dtype.Float32 {
		return fmt.Errorf("unsupported dtype %s", dt)
	}
	ib, ob := in.(*fakeBuf), out.(*fakeBuf)
	var sum float32
	for i := int64(0); i < n; i++ {
		sum += readF32(ib.data, i)
	}
	if op == compute.OpMean && n > 0 {
		sum /= float32(n)
	}
	writeF32(ob.data, 0, sum)
	return nil
}
func (r *fakeRuntime) LaunchMatMul(_ context.Context, _ gpu.Stream, dt dtype.DType, a, b, out gpu.DeviceBuffer, m, n, k int64) error {
	if dt != dtype.Float32 {
		return fmt.Errorf("unsupported dtype %s", dt)
	}
	ab, bb, ob := a.(*fakeBuf), b.(*fakeBuf), out.(*fakeBuf)
	for i := int64(0); i < m; i++ {
		for j := int64(0); j < n; j++ {
			var sum float32
			for p := int64(0); p < k; p++ {
				sum += readF32(ab.data, i*k+p) * readF32(bb.data, p*n+j)
			}
			writeF32(ob.data, i*n+j, sum)
		}
	}
	return nil
}
func (r *fakeRuntime) Close() error { return nil }

func readF32(b []byte, i int64) float32 {
	return math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
}
func writeF32(b []byte, i int64, v float32) {
	binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
}

func TestRuntimeBackendContractWithFakeRuntime(t *testing.T) {
	// Runtime uji in-memory untuk memvalidasi wiring kontrak; bukan bukti GPU fisik.
	dev := accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "fake:0"}
	rt := &fakeRuntime{dev: dev}
	backend, err := gpu.NewRuntimeBackend(rt, dev)
	if err != nil {
		t.Fatalf("NewRuntimeBackend: %v", err)
	}
	ctx := context.Background()
	a, _ := rt.Allocate(ctx, dev, 8)
	b, _ := rt.Allocate(ctx, dev, 8)
	out, _ := rt.Allocate(ctx, dev, 8)
	_ = rt.CopyH2D(ctx, a, []byte{0, 0, 128, 63, 0, 0, 0, 64})  // 1,2
	_ = rt.CopyH2D(ctx, b, []byte{0, 0, 64, 64, 0, 0, 128, 64}) // 3,4
	call := compute.Invocation{
		Inputs: []compute.Argument{
			{Metadata: mustMeta(t, dtype.Float32, 2), Storage: a},
			{Metadata: mustMeta(t, dtype.Float32, 2), Storage: b},
		},
		Outputs: []compute.Argument{{Metadata: mustMeta(t, dtype.Float32, 2), Storage: out}},
	}
	if err := backend.Execute(ctx, compute.KernelSpec{Operation: compute.OpAdd, DType: dtype.Float32, Layout: tensor.LayoutContiguous}, call); err != nil {
		t.Fatalf("Execute: %v", err)
	}
	got := make([]byte, 8)
	_ = rt.CopyD2H(ctx, got, out)
	if readF32(got, 0) != 4 || readF32(got, 1) != 6 {
		t.Fatalf("got %v %v", readF32(got, 0), readF32(got, 1))
	}
}

func mustMeta(t *testing.T, dt dtype.DType, n int64) tensor.Metadata {
	t.Helper()
	sh, err := shape.New(n)
	if err != nil {
		t.Fatal(err)
	}
	md, err := tensor.NewMetadata(dt, sh)
	if err != nil {
		t.Fatal(err)
	}
	return md
}

func TestRuntimeBackendDispatchAndCPUFallback(t *testing.T) {
	// Memvalidasi wiring dispatch/fallback level kontrak; bukan bukti GPU fisik.
	dev := accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "fake:0"}
	rt := &fakeRuntime{dev: dev}
	gpuBackend, err := gpu.NewRuntimeBackend(rt, dev)
	if err != nil {
		t.Fatalf("NewRuntimeBackend: %v", err)
	}
	reg := compute.NewRegistry()
	if err := reg.Register(gpuBackend); err != nil {
		t.Fatalf("Register gpu: %v", err)
	}
	if err := reg.Register(compute.NewReferenceCPUBackend()); err != nil {
		t.Fatalf("Register cpu: %v", err)
	}

	ctx := context.Background()
	a, _ := rt.Allocate(ctx, dev, 8)
	b, _ := rt.Allocate(ctx, dev, 8)
	out, _ := rt.Allocate(ctx, dev, 8)
	_ = rt.CopyH2D(ctx, a, []byte{0, 0, 128, 63, 0, 0, 0, 64})
	_ = rt.CopyH2D(ctx, b, []byte{0, 0, 64, 64, 0, 0, 128, 64})
	call := compute.Invocation{
		Inputs:  []compute.Argument{{Metadata: mustMeta(t, dtype.Float32, 2), Storage: a}, {Metadata: mustMeta(t, dtype.Float32, 2), Storage: b}},
		Outputs: []compute.Argument{{Metadata: mustMeta(t, dtype.Float32, 2), Storage: out}},
	}
	spec := compute.KernelSpec{Operation: compute.OpAdd, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	decision, err := reg.Explain(spec, call)
	if err != nil {
		t.Fatalf("Explain: %v", err)
	}
	if decision.Selected != gpuBackend.Name() {
		t.Fatalf("selected=%q want %q", decision.Selected, gpuBackend.Name())
	}
	if err := reg.Execute(ctx, spec, call); err != nil {
		t.Fatalf("Execute: %v", err)
	}

	// Jika backend GPU tidak terdaftar, registry memilih reference CPU (fallback).
	regCPU := compute.NewRegistry()
	if err := regCPU.Register(compute.NewReferenceCPUBackend()); err != nil {
		t.Fatalf("Register cpu: %v", err)
	}
	cpuDecision, err := regCPU.Explain(spec, compute.Invocation{
		Inputs:  []compute.Argument{{Metadata: mustMeta(t, dtype.Float32, 2), Storage: &fakeBuf{dev: dev, data: make([]byte, 8)}}, {Metadata: mustMeta(t, dtype.Float32, 2), Storage: &fakeBuf{dev: dev, data: make([]byte, 8)}}},
		Outputs: []compute.Argument{{Metadata: mustMeta(t, dtype.Float32, 2), Storage: &fakeBuf{dev: dev, data: make([]byte, 8)}}},
	})
	if err != nil {
		t.Fatalf("Explain cpu fallback: %v", err)
	}
	if cpuDecision.Selected == "" {
		t.Fatal("expected cpu backend selected")
	}

	if err := reg.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
}
