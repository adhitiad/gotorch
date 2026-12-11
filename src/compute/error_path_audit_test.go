package compute

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// float64Arg creates a contiguous float64 Argument for the given dims.
func float64Arg(t *testing.T, dims ...int64) Argument {
	t.Helper()
	sh, err := shape.New(dims...)
	if err != nil {
		t.Fatal(err)
	}
	meta, err := tensor.NewMetadata(dtype.Float64, sh)
	if err != nil {
		t.Fatal(err)
	}
	size, err := meta.RequiredBytes()
	if err != nil {
		t.Fatal(err)
	}
	s, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Release() })
	return Argument{Metadata: meta, Storage: s}
}

// TestErrorPathKernelSpecValidation memastikan KernelSpec.Validate menolak
// input tidak valid dengan error eksplisit, bukan hasil menyesatkan.
func TestErrorPathKernelSpecValidation(t *testing.T) {
	// Operasi kosong.
	if err := (KernelSpec{Operation: "", DType: dtype.Float64, Layout: tensor.LayoutContiguous}).Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("empty op: %v", err)
	}
	// DType invalid.
	if err := (KernelSpec{Operation: OpAdd, DType: dtype.Invalid, Layout: tensor.LayoutContiguous}).Validate(); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("invalid dtype: %v", err)
	}
	// Layout invalid.
	if err := (KernelSpec{Operation: OpAdd, DType: dtype.Float64, Layout: tensor.Layout(99)}).Validate(); !errors.Is(err, errs.ErrInvalidLayout) {
		t.Fatalf("invalid layout: %v", err)
	}
}

// TestErrorPathInvocationValidation memastikan Invocation.Validate menolak
// argumen tidak valid dengan error eksplisit.
func TestErrorPathInvocationValidation(t *testing.T) {
	// Tanpa output.
	if err := (Invocation{}).Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("no outputs: %v", err)
	}
	// Storage nil.
	sh1, _ := shape.New(1)
	meta1, _ := tensor.NewMetadata(dtype.Float64, sh1)
	arg := Argument{Metadata: meta1}
	if err := (Invocation{Outputs: []Argument{arg}}).Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil storage: %v", err)
	}
}

// TestErrorPathRunNilArgs memastikan Run menolak konteks/backend nol.
func TestErrorPathRunNilArgs(t *testing.T) {
	backend := NewReferenceCPUBackend()
	spec := KernelSpec{Operation: OpAdd, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	call := Invocation{Outputs: []Argument{float64Arg(t, 1)}}

	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if err := Run(nil, backend, spec, call); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil ctx: %v", err)
	}
	if err := Run(context.Background(), nil, spec, call); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil backend: %v", err)
	}
}

// TestErrorPathUnsupportedDType memastikan backend reference menolak dtype
// non-float dengan ErrUnsupportedBackend (dari Supords) bukan hasil diam-diam.
func TestErrorPathUnsupportedDType(t *testing.T) {
	backend := NewReferenceCPUBackend()
	for _, dt := range []dtype.DType{dtype.Int32, dtype.Complex64, dtype.Bool, dtype.Uint8} {
		call := Invocation{Outputs: []Argument{float64Arg(t, 1)}}
		spec := KernelSpec{Operation: OpAdd, DType: dt, Layout: tensor.LayoutContiguous}
		if err := Run(context.Background(), backend, spec, call); !errors.Is(err, errs.ErrUnsupportedBackend) {
			t.Fatalf("dtype %s: got %v, want ErrUnsupportedBackend", dt, err)
		}
	}
}

// TestErrorPathUnsupportedOperation memastikan operasi yang tidak dikenal
// ditolak dengan ErrUnsupportedBackend.
func TestErrorPathUnsupportedOperation(t *testing.T) {
	backend := NewReferenceCPUBackend()
	call := Invocation{Outputs: []Argument{float64Arg(t, 1)}}
	spec := KernelSpec{Operation: "unknown-op", DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	if err := Run(context.Background(), backend, spec, call); !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("unknown op: %v", err)
	}
}

// TestErrorPathBinaryShapeMismatch memastikan operasi biner dengan shape tidak
// cocok ditolak (Supords mengembalikan false) bukan dieksekusi diam-diam.
func TestErrorPathBinaryShapeMismatch(t *testing.T) {
	backend := NewReferenceCPUBackend()
	a := float64Arg(t, 3)
	b := float64Arg(t, 4)
	out := float64Arg(t, 3)
	spec := KernelSpec{Operation: OpAdd, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	call := Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{out}}
	if err := Run(context.Background(), backend, spec, call); !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("shape mismatch: %v", err)
	}
}

// TestErrorPathMatMulDimMismatch memastikan matmul dengan inner dimensi tidak
// cocok ditolak bukan menghasilkan output salah.
func TestErrorPathMatMulDimMismatch(t *testing.T) {
	backend := NewReferenceCPUBackend()
	a := float64Arg(t, 2, 3) // [2,3]
	b := float64Arg(t, 4, 2) // [4,2], inner 3 != 4
	out := float64Arg(t, 2, 2)
	spec := KernelSpec{Operation: OpMatMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	call := Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{out}}
	if err := Run(context.Background(), backend, spec, call); !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("matmul dim mismatch: %v", err)
	}
}

// TestErrorPathStridedLayoutNotSupported memastikan layout strided tidak
// didukung reference backend dan ditolak dengan ErrUnsupportedBackend.
func TestErrorPathStridedLayoutNotSupported(t *testing.T) {
	backend := NewReferenceCPUBackend()
	arg := float64Arg(t, 4)
	spec := KernelSpec{Operation: OpNeg, DType: dtype.Float64, Layout: tensor.LayoutStrided}
	call := Invocation{Inputs: []Argument{arg}, Outputs: []Argument{arg}}
	if err := Run(context.Background(), backend, spec, call); !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("strided: %v", err)
	}
}

// TestErrorPathEmptyRegistry memastikan registry kosong menolak dispatch.
func TestErrorPathEmptyRegistry(t *testing.T) {
	registry := NewRegistry()
	spec := KernelSpec{Operation: OpAdd, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	call := Invocation{Outputs: []Argument{float64Arg(t, 1)}}
	if _, err := registry.Select(spec, call); !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("empty registry: %v", err)
	}
}

// TestErrorPathClosedRegistry memastikan registry yang sudah ditutup menolak
// pendaftaran dan dispatch baru.
func TestErrorPathClosedRegistry(t *testing.T) {
	registry := NewRegistry()
	if err := registry.Close(); err != nil {
		t.Fatal(err)
	}
	if err := registry.Close(); err != nil {
		t.Fatalf("second close: %v", err)
	}
	if err := registry.Register(NewReferenceCPUBackend()); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("register closed: %v", err)
	}
	spec := KernelSpec{Operation: OpAdd, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	call := Invocation{Outputs: []Argument{float64Arg(t, 1)}}
	if _, err := registry.Select(spec, call); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("select closed: %v", err)
	}
	if names := registry.Backends(); names != nil {
		t.Fatalf("backends after close should be nil, got %v", names)
	}
}

// TestErrorPathExecuteRejectsUnsupported memastikan Execute pada backend
// reference untuk operasi tidak didukung mengembalikan ErrUnsupportedBackend
// (karena Supports mengembalikan false sebelum switch operasi).
func TestErrorPathExecuteRejectsUnsupported(t *testing.T) {
	backend := NewReferenceCPUBackend()
	call := Invocation{Outputs: []Argument{float64Arg(t, 1)}}
	spec := KernelSpec{Operation: "made-up-op", DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	if err := backend.Execute(context.Background(), spec, call); !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("execute unsupported op: %v", err)
	}
}

// TestErrorPathMeanEmpty memastikan mean pada tensor kosong mengembalikan
// ErrInvalidArgument, bukan 0 atau panic.
func TestErrorPathMeanEmpty(t *testing.T) {
	backend := NewReferenceCPUBackend()
	sh, _ := shape.New(0, 3)
	meta, _ := tensor.NewMetadata(dtype.Float64, sh)
	size, _ := meta.RequiredBytes()
	s, _ := storage.NewHeapAllocator().Allocate(context.Background(), size)
	t.Cleanup(func() { _ = s.Release() })
	in := Argument{Metadata: meta, Storage: s}
	out := float64Arg(t)
	if err := Run(context.Background(), backend, KernelSpec{Operation: OpMean, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{in}, Outputs: []Argument{out}}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("mean empty: %v", err)
	}
}
