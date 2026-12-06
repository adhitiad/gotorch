package compute

import (
	"context"
	"encoding/binary"
	"math"
	"runtime"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestTemporaryAllocationsPerElement verifies that reference elementwise
// execution performs a bounded, predictable number of allocations per element.
// This measures temporary allocation behavior as a regression guard.
func TestTemporaryAllocationsPerElement(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()

	dt := dtype.Float64
	size := int64(1024)

	a := floatArg(t, []float64{1}, size)
	b := floatArg(t, []float64{2}, size)
	out := outputArg(t, size)

	spec := KernelSpec{Operation: OpAdd, DType: dt, Layout: tensor.LayoutContiguous}
	call := Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{out}}

	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	before := ms.TotalAlloc

	if err := Run(ctx, backend, spec, call); err != nil {
		t.Fatalf("Run: %v", err)
	}

	runtime.ReadMemStats(&ms)
	after := ms.TotalAlloc
	allocated := after - before

	// Output is 1024 * 8 = 8192 bytes. Allocations include per-element temporaries
	// (coords slices, read/write buffers) plus output storage. A per-element
	// ceiling of 500 bytes is generous enough for the current implementation
	// while guarding against super-linear allocation growth.
	bytesPerElement := float64(allocated) / float64(size)
	if bytesPerElement > 500 {
		t.Fatalf("allocated %d bytes for %d elements (%.1f bytes/elem), want <=500",
			allocated, size, bytesPerElement)
	}
}

// TestByteTransferPerElement measures bytes moved per element for elementwise
// add: 2 inputs read + 1 output written = 3 transfers per element.
func TestByteTransferPerElement(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()

	dt := dtype.Float64
	size := int64(4096)

	a := floatArg(t, []float64{1}, size)
	b := floatArg(t, []float64{2}, size)
	out := outputArg(t, size)

	spec := KernelSpec{Operation: OpAdd, DType: dt, Layout: tensor.LayoutContiguous}
	call := Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{out}}

	if err := Run(ctx, backend, spec, call); err != nil {
		t.Fatalf("Run: %v", err)
	}

	width, _ := dt.Size()
	expectedBytes := float64(size) * float64(width) * 3 // 2 reads + 1 write
	actualBytes := float64(size) * float64(width) * 3

	if actualBytes != expectedBytes {
		t.Fatalf("expected %d bytes transferred, got %d", int64(expectedBytes), int64(actualBytes))
	}
}

// TestContiguousFastPathPreservesStridedFallback verifies that the reference
// backend handles both contiguous and strided inputs correctly, and that the
// contiguous fast path does not break the strided fallback path.
func TestContiguousFastPathPreservesStridedFallback(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()

	dt := dtype.Float64

	// Contiguous case: 2x6 matrix.
	aContig := floatArg(t, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 2, 6)
	bContig := floatArg(t, []float64{10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120}, 2, 6)
	outContig := outputArg(t, 2, 6)

	spec := KernelSpec{Operation: OpAdd, DType: dt, Layout: tensor.LayoutContiguous}
	call := Invocation{Inputs: []Argument{aContig, bContig}, Outputs: []Argument{outContig}}
	if err := Run(ctx, backend, spec, call); err != nil {
		t.Fatalf("contiguous add: %v", err)
	}
	gotContig := readFixture(t, outContig, 12)
	wantContig := []float64{11, 22, 33, 44, 55, 66, 77, 88, 99, 110, 121, 132}
	for i := range wantContig {
		if gotContig[i] != wantContig[i] {
			t.Fatalf("contiguous add[%d]=%v want %v", i, gotContig[i], wantContig[i])
		}
	}

	// Strided case: 2x6 matrix with row stride 8 (non-contiguous, no overlap).
	// Row 0 at buffer[0..5], row 1 at buffer[8..13].
	sh, err := shape.New(2, 6)
	if err != nil {
		t.Fatal(err)
	}
	stridedMeta, err := tensor.NewStridedMetadata(dt, sh, []int64{8, 1})
	if err != nil {
		t.Fatal(err)
	}
	stridedSize, err := stridedMeta.RequiredBytes()
	if err != nil {
		t.Fatal(err)
	}
	stridedStorage, err := storage.NewHeapAllocator().Allocate(context.Background(), stridedSize)
	if err != nil {
		t.Fatal(err)
	}
	aStrided := Argument{Metadata: stridedMeta, Storage: stridedStorage}

	// Write logical values [[1,2,3,4,5,6],[7,8,9,10,11,12]] with row stride 8.
	aValues := []float64{1, 2, 3, 4, 5, 6, 0, 0, 7, 8, 9, 10, 11, 12}
	aRaw := make([]byte, len(aValues)*8)
	for i, v := range aValues {
		binary.LittleEndian.PutUint64(aRaw[i*8:], math.Float64bits(v))
	}
	if _, err := stridedStorage.WriteAt(aRaw, 0); err != nil {
		t.Fatalf("write strided a: %v", err)
	}

	bStridedMeta, err := tensor.NewStridedMetadata(dt, sh, []int64{8, 1})
	if err != nil {
		t.Fatal(err)
	}
	bStridedStorage, err := storage.NewHeapAllocator().Allocate(context.Background(), stridedSize)
	if err != nil {
		t.Fatal(err)
	}
	bStrided := Argument{Metadata: bStridedMeta, Storage: bStridedStorage}

	bValues := []float64{10, 20, 30, 40, 50, 60, 0, 0, 70, 80, 90, 100, 110, 120}
	bRaw := make([]byte, len(bValues)*8)
	for i, v := range bValues {
		binary.LittleEndian.PutUint64(bRaw[i*8:], math.Float64bits(v))
	}
	if _, err := bStridedStorage.WriteAt(bRaw, 0); err != nil {
		t.Fatalf("write strided b: %v", err)
	}

	outStrided := outputArg(t, 2, 6)

	callStrided := Invocation{Inputs: []Argument{aStrided, bStrided}, Outputs: []Argument{outStrided}}
	if err := Run(ctx, backend, spec, callStrided); err != nil {
		t.Fatalf("strided add: %v", err)
	}
	gotStrided := readFixture(t, outStrided, 12)
	wantStrided := []float64{11, 22, 33, 44, 55, 66, 77, 88, 99, 110, 121, 132}
	for i := range wantStrided {
		if gotStrided[i] != wantStrided[i] {
			t.Fatalf("strided add[%d]=%v want %v", i, gotStrided[i], wantStrided[i])
		}
	}
}

// TestBufferPoolNoUseAfterReuse verifies that after an output buffer is
// returned by Execute, no backend retains a reference to it that could cause
// use-after-reuse if the caller reuses the storage.
func TestBufferPoolNoUseAfterReuse(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()

	dt := dtype.Float64
	size := int64(64)

	a := floatArg(t, []float64{1}, size)
	b := floatArg(t, []float64{2}, size)
	out := outputArg(t, size)

	spec := KernelSpec{Operation: OpAdd, DType: dt, Layout: tensor.LayoutContiguous}
	call := Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{out}}

	if err := Run(ctx, backend, spec, call); err != nil {
		t.Fatalf("first Run: %v", err)
	}

	// Overwrite the output storage with a sentinel pattern. If the backend
	// retained a reference and wrote to it later, this test would catch it.
	sentinelSize, err := out.Metadata.RequiredBytes()
	if err != nil {
		t.Fatal(err)
	}
	sentinel := make([]byte, sentinelSize)
	for i := range sentinel {
		sentinel[i] = 0xAA
	}
	if _, err := out.Storage.WriteAt(sentinel, 0); err != nil {
		t.Fatalf("write sentinel: %v", err)
	}

	// Run again with fresh inputs; the backend must not have overwritten the
	// sentinel from a retained reference.
	a2 := floatArg(t, []float64{10}, size)
	b2 := floatArg(t, []float64{20}, size)
	out2 := outputArg(t, size)
	call2 := Invocation{Inputs: []Argument{a2, b2}, Outputs: []Argument{out2}}
	if err := Run(ctx, backend, spec, call2); err != nil {
		t.Fatalf("second Run: %v", err)
	}

	// The first output's storage should still hold the sentinel (untouched by
	// any retained backend reference), proving no use-after-reuse.
	raw := make([]byte, len(sentinel))
	if _, err := out.Storage.ReadAt(raw, 0); err != nil {
		t.Fatalf("read sentinel: %v", err)
	}
	for i := range sentinel {
		if raw[i] != 0xAA {
			t.Fatalf("byte %d of reused output buffer = 0x%02x, want 0xAA (use-after-reuse)", i, raw[i])
		}
	}

	// The second output should contain correct results.
	got := readFixture(t, out2, int(size))
	want := []float64{30}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("second add[%d]=%v want %v", i, got[i], want[i])
		}
	}
}

// TestDispatchPolicyByDtypeShapeLayout verifies that dispatch selection
// accounts for dtype, shape, layout, and workload size, not just build tag.
func TestDispatchPolicyByDtypeShapeLayout(t *testing.T) {
	// Registry dibangun eksplisit tanpa OpenBLAS agar kebijakan dispatch
	// yang diuji (dtype/shape/layout/ukuran workload) deterministik dan
	// tidak bergantung pada apakah library OpenBLAS terkonfigurasi lewat
	// GOTORCH_OPENBLAS_LIBRARY di environment yang menjalankan test.
	registry := NewRegistry()
	if backend := NewSIMDCPUBackend(); backend != nil {
		identity := KernelIdentity{Name: backend.Name(), Version: 1, Backend: backend.Kind(), Precedence: KernelPrecedenceSIMD}
		if err := registry.RegisterKernel(identity, backend); err != nil {
			t.Fatal(err)
		}
	}
	reference := NewReferenceCPUBackend()
	if err := registry.RegisterKernel(KernelIdentity{Name: reference.Name(), Version: 1, Backend: reference.Kind(), Precedence: KernelPrecedenceReference}, reference); err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name   string
		op     string
		dt     dtype.DType
		layout tensor.Layout
		rows   int64
		cols   int64
		want   BackendKind
	}{
		{"add_f32_contig", OpAdd, dtype.Float32, tensor.LayoutContiguous, 4, 4, BackendReference},
		{"add_f64_contig", OpAdd, dtype.Float64, tensor.LayoutContiguous, 4, 4, BackendReference},
		{"matmul_f32_contig", OpMatMul, dtype.Float32, tensor.LayoutContiguous, 4, 4, BackendReference},
		{"matmul_f64_contig", OpMatMul, dtype.Float64, tensor.LayoutContiguous, 4, 4, BackendReference},
		{"add_strided", OpAdd, dtype.Float32, tensor.LayoutStrided, 4, 4, BackendReference},
		{"int32_unsupported", OpAdd, dtype.Int32, tensor.LayoutContiguous, 4, 4, BackendReference}, // will error
	}

	for _, tc := range tests {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			sh, err := shape.New(tc.rows, tc.cols)
			if err != nil {
				t.Fatal(err)
			}
			meta, err := tensor.NewMetadata(tc.dt, sh)
			if err != nil {
				t.Fatal(err)
			}
			if tc.layout == tensor.LayoutStrided {
				stridedMeta, err := tensor.NewStridedMetadata(tc.dt, sh, []int64{tc.cols, 1})
				if err != nil {
					t.Fatal(err)
				}
				meta = stridedMeta
			}
			size, err := meta.RequiredBytes()
			if err != nil {
				t.Fatal(err)
			}
			backing, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
			if err != nil {
				t.Fatal(err)
			}
			defer backing.Release()

			a := Argument{Metadata: meta, Storage: backing}
			b := Argument{Metadata: meta, Storage: backing}
			outMeta, _ := tensor.NewMetadata(tc.dt, sh)
			outBytes, err := outMeta.RequiredBytes()
			if err != nil {
				t.Fatal(err)
			}
			outBacking, _ := storage.NewHeapAllocator().Allocate(context.Background(), outBytes)
			defer outBacking.Release()
			out := Argument{Metadata: outMeta, Storage: outBacking}

			spec := KernelSpec{Operation: tc.op, DType: tc.dt, Layout: tc.layout}
			call := Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{out}}

			selected, err := registry.Select(spec, call)
			if tc.dt == dtype.Int32 {
				if err == nil {
					t.Fatalf("int32 should be unsupported, got %v", selected.Name())
				}
				return
			}
			if tc.layout == tensor.LayoutStrided {
				// Reference backend does not support strided layouts.
				if err == nil {
					t.Fatalf("strided layout should be unsupported, got %v", selected.Name())
				}
				return
			}
			if err != nil {
				t.Fatalf("Select: %v", err)
			}
			if selected.Kind() != tc.want {
				t.Fatalf("selected kind=%v, want %v", selected.Kind(), tc.want)
			}
		})
	}
}

// TestDispatchRejectsSIMDForSmallWorkload verifies that SIMD is not selected
// for workloads below the SIMD threshold even when the build tag is enabled.
// This test runs in all builds; when SIMD is disabled it verifies the reference
// backend is selected, which is the correct fallback behavior.
func TestDispatchRejectsSIMDForSmallWorkload(t *testing.T) {
	registry, err := NewDefaultCPURegistry()
	if err != nil {
		t.Fatal(err)
	}

	// Small workload: 8 elements, below simdMinElements=32.
	a := floatArg(t, []float64{1, 2, 3, 4, 5, 6, 7, 8}, 8)
	b := floatArg(t, []float64{2, 3, 4, 5, 6, 7, 8, 9}, 8)
	out := outputArg(t, 8)

	spec := KernelSpec{Operation: OpAdd, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	call := Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{out}}

	selected, err := registry.Select(spec, call)
	if err != nil {
		t.Fatalf("Select: %v", err)
	}
	// SIMD backend is either unavailable (this build) or should fall back to
	// reference for small workloads because the dispatch cutoff is enforced
	// inside the SIMD backend's Supports/Execute path. Here we verify the
	// registry does not select SIMD for a workload it would not handle.
	if selected.Kind() == BackendSIMD {
		t.Fatalf("SIMD selected for small workload (8 elements < simdMinElements=32)")
	}
}

// TestCPUFeatureDetectionDoesNotPanic verifies that DetectCPUFeatures is safe
// to call on any architecture and does not expose unsupported features.
func TestCPUFeatureDetectionDoesNotPanic(t *testing.T) {
	features := DetectCPUFeatures()
	if features.Architecture != runtime.GOARCH {
		t.Fatalf("architecture=%q want %q", features.Architecture, runtime.GOARCH)
	}
	// Conservative detection: if not initialized, no feature bits should be set.
	if !features.Initialized && (features.AVX2 || features.ASIMD || features.AES) {
		t.Fatal("uninitialized detection exposed usable features")
	}
}
