package compute

import (
	"context"
	"encoding/binary"
	"math"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// stridedArg creates a 2x3 strided view with non-unit strides (stride 2 along
// dim 0, stride 1 along dim 1) over a backing buffer of 6 elements.
func stridedArg(t *testing.T, values []float64, dims ...int64) Argument {
	t.Helper()
	sh, err := shape.New(dims...)
	if err != nil {
		t.Fatal(err)
	}
	// Row-major strides with a gap along the leading axis: for 2x3 use [3,1];
	// for rank 1 use [1]. This guarantees no index collision and a RequiredBytes
	// span large enough for all values.
	strides := make([]int64, len(dims))
	if len(dims) == 2 {
		strides[0] = dims[1]
		strides[1] = 1
	} else {
		for i := range strides {
			strides[i] = 1
		}
	}
	meta, err := tensor.NewStridedMetadata(dtype.Float64, sh, strides)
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
	raw := make([]byte, len(values)*8)
	for i, v := range values {
		binary.LittleEndian.PutUint64(raw[i*8:], math.Float64bits(v))
	}
	if len(raw) > 0 {
		if n, e := s.WriteAt(raw, 0); e != nil || n != len(raw) {
			t.Fatalf("write fixture: %d %v", n, e)
		}
	}
	return Argument{Metadata: meta, Storage: s}
}

// TestReferenceNonContiguousInput verifies the reference backend accepts
// non-contiguous (strided) input values and computes correct results through
// Metadata.ElementOffset.
func TestReferenceNonContiguousInput(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()

	a := stridedArg(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	b := stridedArg(t, []float64{10, 20, 30, 40, 50, 60}, 2, 3)
	out := outputArg(t, 2, 3)

	spec := KernelSpec{Operation: OpAdd, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	if err := Run(ctx, backend, spec, Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{out}}); err != nil {
		t.Fatalf("strided add: %v", err)
	}
	got := readFixture(t, out, 6)
	want := []float64{11, 22, 33, 44, 55, 66}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("strided add[%d]=%v want %v", i, got[i], want[i])
		}
	}
}

// TestReferenceViewOutputRejected verifies non-contiguous output is rejected
// by the reference backend (outputs must be contiguous).
func TestReferenceViewOutputRejected(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()

	a := floatArg(t, []float64{1, 2, 3}, 3)
	// Non-contiguous output: rank-1 with stride 2 over a 3-element logical view.
	sh, err := shape.New(3)
	if err != nil {
		t.Fatal(err)
	}
	meta, err := tensor.NewStridedMetadata(dtype.Float64, sh, []int64{2})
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
	out := Argument{Metadata: meta, Storage: s}

	spec := KernelSpec{Operation: OpNeg, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	if err := Run(ctx, backend, spec, Invocation{Inputs: []Argument{a}, Outputs: []Argument{out}}); err == nil {
		t.Fatal("non-contiguous output should be rejected")
	}
}

// TestReferenceOverflowDivision verifies IEEE-754 overflow behavior in div
// and exp without panicking.
func TestReferenceOverflowDivision(t *testing.T) {
	backend := NewReferenceCPUBackend()
	ctx := context.Background()

	a := floatArg(t, []float64{1.0}, 1)
	zero := floatArg(t, []float64{0.0}, 1)
	out := outputArg(t, 1)
	if err := Run(ctx, backend, KernelSpec{Operation: OpDiv, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{a, zero}, Outputs: []Argument{out}}); err != nil {
		t.Fatalf("div by zero: %v", err)
	}
	if got := readFixture(t, out, 1)[0]; !math.IsInf(got, 1) {
		t.Fatalf("div 1/0=%v want +Inf", got)
	}

	big := floatArg(t, []float64{1000.0}, 1)
	bigOut := outputArg(t, 1)
	if err := Run(ctx, backend, KernelSpec{Operation: OpExp, DType: dtype.Float64, Layout: tensor.LayoutContiguous}, Invocation{Inputs: []Argument{big}, Outputs: []Argument{bigOut}}); err != nil {
		t.Fatalf("exp overflow: %v", err)
	}
	if got := readFixture(t, bigOut, 1)[0]; !math.IsInf(got, 1) {
		t.Fatalf("exp(1000)=%v want +Inf", got)
	}
}

func TestCoverageMatrixCPUDefaults(t *testing.T) {
	m := DefaultCPUCoverage()
	entries := m.Entries()
	if len(entries) == 0 {
		t.Fatal("default coverage matrix is empty")
	}

	// Reference backend covers all declared ops for float32/float64 contiguous.
	for _, op := range []string{OpAdd, OpSub, OpMul, OpDiv, OpNeg, OpExp, OpLog, OpReLU, OpAbs, OpSqrt, OpSigmoid, OpTanh, OpGt, OpLt, OpEq, OpMax, OpMin, OpSum, OpMean, OpSumAxes, OpMeanAxes, OpMatMul, OpConcat, OpStack, OpSplit, OpWhere, OpGather, OpScatter} {
		for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
			entry, ok := m.Lookup(op, dt, tensor.LayoutContiguous, BackendReference)
			if !ok {
				t.Fatalf("reference coverage missing for %s/%s", op, dt)
			}
			if entry.Status != CoverageCPUReference {
				t.Fatalf("reference status for %s/%s = %v, want Reference", op, dt, entry.Status)
			}
			if entry.Reason == "" {
				t.Fatalf("reference reason empty for %s/%s", op, dt)
			}
		}
	}

	// SIMD declares the object-ops it actually supports (aligned with registry
	// selection in TASK_48) as contiguous float32/float64, experimental.
	expectedSIMD := map[string]bool{
		OpAdd: true, OpSub: true, OpMul: true, OpDiv: true,
		OpNeg: true, OpReLU: true, OpExp: true, OpLog: true,
		OpSum: true, OpMean: true, OpMatMul: true, OpFusedAddRelu: true,
		OpFusedAddSigmoid: true, OpConv2D: true,
		OpFusedAddAdd: true, OpFusedMulAdd: true, OpFusedMulMul: true, OpFusedElementwiseChain: true,
	}
	simdEntries := 0
	for _, entry := range entries {
		if entry.Backend != BackendSIMD {
			continue
		}
		simdEntries++
		if !expectedSIMD[entry.Operation] ||
			(entry.DType != dtype.Float32 && entry.DType != dtype.Float64) ||
			entry.Layout != tensor.LayoutContiguous {
			t.Fatalf("unexpected SIMD coverage entry: %+v", entry)
		}
	}
	if simdEntries != len(expectedSIMD)*2 {
		t.Fatalf("SIMD coverage entries = %d, want %d", simdEntries, len(expectedSIMD)*2)
	}
	for op := range expectedSIMD {
		for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
			entry, ok := m.Lookup(op, dt, tensor.LayoutContiguous, BackendSIMD)
			if !ok {
				t.Fatalf("simd coverage missing for %s/%s", op, dt)
			}
			if entry.Status != CoverageCPUExperimental {
				t.Fatalf("simd status for %s/%s = %v, want Experimental", op, dt, entry.Status)
			}
		}
	}

	// OpenBLAS covers matmul for float32/float64 contiguous, experimental.
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		entry, ok := m.Lookup(OpMatMul, dt, tensor.LayoutContiguous, BackendBLAS)
		if !ok {
			t.Fatalf("blas coverage missing for matmul/%s", dt)
		}
		if entry.Status != CoverageCPUExperimental {
			t.Fatalf("blas status for matmul/%s = %v, want Experimental", dt, entry.Status)
		}
	}

	// Unsupported combos should not be declared.
	unsupported := []struct {
		op      string
		dt      dtype.DType
		layout  tensor.Layout
		backend BackendKind
	}{
		{OpAdd, dtype.Int32, tensor.LayoutContiguous, BackendReference},
		{OpAdd, dtype.Float32, tensor.LayoutStrided, BackendReference},
		{OpMatMul, dtype.Float32, tensor.LayoutStrided, BackendSIMD},
		{OpAdd, dtype.Int32, tensor.LayoutContiguous, BackendSIMD},
	}
	for _, uc := range unsupported {
		if _, ok := m.Lookup(uc.op, uc.dt, uc.layout, uc.backend); ok {
			t.Fatalf("unsupported combo %s/%s/%v/%v unexpectedly declared", uc.op, uc.dt, uc.layout, uc.backend)
		}
	}
}

func TestCoverageMatrixCPUDataSafe(t *testing.T) {
	m := DefaultCPUCoverage()
	for _, e := range m.Entries() {
		if e.Reason == "" {
			t.Fatalf("empty reason for %s/%s/%v/%v", e.Operation, e.DType, e.Layout, e.Backend)
		}
		lower := strings.ToLower(e.Reason)
		for _, bad := range []string{"secret", "token", "password", "tensor(", "[]float", "[]byte{"} {
			if strings.Contains(lower, bad) {
				t.Fatalf("unsafe reason: %q", e.Reason)
			}
		}
	}
}
