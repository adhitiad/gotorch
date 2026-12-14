// Konformansi Batched MatMul (T25.6): semantik broadcast batch backend
// referensi Pure Go dibandingkan dengan loop naif independen di test,
// penolakan terkontrol untuk bentuk tak valid, nilai ekstrem dan khusus,
// layout strided, fused relu batched, serta keputusan seleksi registry
// (fallback ke referensi terlihat lewat Explain, bukan diam-diam).
package compute

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// naiveBatchedMatMul menghitung referensi independen dengan loop eksplisit:
// batch di-broadcast right-aligned, akumulasi float64 serial per elemen.
func naiveBatchedMatMul(aVals []float64, aDims []int64, bVals []float64, bDims []int64) []float64 {
	batchA := aDims[:len(aDims)-2]
	batchB := bDims[:len(bDims)-2]
	batchOut, _ := broadcastShapeDims(batchA, batchB)
	outDims := append(append([]int64{}, batchOut...), aDims[len(aDims)-2], bDims[len(bDims)-1])
	rows, inner, cols := aDims[len(aDims)-2], aDims[len(aDims)-1], bDims[len(bDims)-1]
	flat := func(dims []int64, coords []int64) int64 {
		idx := int64(0)
		stride := int64(1)
		for d := len(dims) - 1; d >= 0; d-- {
			idx += coords[d] * stride
			stride *= dims[d]
		}
		return idx
	}
	numel := func(dims []int64) int64 {
		n := int64(1)
		for _, d := range dims {
			n *= d
		}
		return n
	}
	out := make([]float64, numel(outDims))
	aCoords := make([]int64, len(aDims))
	bCoords := make([]int64, len(bDims))
	outCoords := make([]int64, len(outDims))
	mapCoords := func(outBatch []int64, inBatch []int64, dst []int64) {
		off := len(batchOut) - len(inBatch)
		for i, d := range inBatch {
			if d == 1 {
				dst[i] = 0
			} else {
				dst[i] = outBatch[off+i]
			}
		}
	}
	totalBatches := numel(batchOut)
	for batch := int64(0); batch < totalBatches; batch++ {
		rem := batch
		for d := len(batchOut) - 1; d >= 0; d-- {
			outCoords[d] = rem % batchOut[d]
			rem /= batchOut[d]
		}
		mapCoords(outCoords[:len(batchOut)], batchA, aCoords)
		mapCoords(outCoords[:len(batchOut)], batchB, bCoords)
		for r := int64(0); r < rows; r++ {
			for c := int64(0); c < cols; c++ {
				sum := 0.0
				for k := int64(0); k < inner; k++ {
					ac := append([]int64{}, aCoords...)
					ac[len(ac)-2], ac[len(ac)-1] = r, k
					bc := append([]int64{}, bCoords...)
					bc[len(bc)-2], bc[len(bc)-1] = k, c
					sum += aVals[flat(aDims, ac)] * bVals[flat(bDims, bc)]
				}
				oc := append([]int64{}, outCoords...)
				oc[len(oc)-2], oc[len(oc)-1] = r, c
				out[flat(outDims, oc)] = sum
			}
		}
	}
	return out
}

func runBatchedMatMul(t *testing.T, backend Backend, dt dtype.DType, op string, aVals []float64, aDims []int64, bVals []float64, bDims []int64, outDims []int64) []float64 {
	t.Helper()
	a := floatArgDT(t, dt, aVals, aDims...)
	b := floatArgDT(t, dt, bVals, bDims...)
	out := outputArgDT(t, dt, outDims...)
	spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
	if err := Run(context.Background(), backend, spec, Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{out}}); err != nil {
		t.Fatalf("Run(%s): %v", op, err)
	}
	n, err := out.Metadata.Numel()
	if err != nil {
		t.Fatal(err)
	}
	vals := make([]float64, n)
	for i := int64(0); i < n; i++ {
		v, err := readFloat(out, i, dt)
		if err != nil {
			t.Fatal(err)
		}
		vals[i] = v
	}
	return vals
}

func assertCloseToNaive(t *testing.T, dt dtype.DType, got, want []float64) {
	t.Helper()
	tol, ok := DefaultTolerance(OpMatMul, dt)
	if !ok {
		t.Fatalf("missing tolerance for %s", dt)
	}
	if len(got) != len(want) {
		t.Fatalf("len(got)=%d len(want)=%d", len(got), len(want))
	}
	for i := range want {
		if !tol.Close(got[i], want[i]) {
			t.Fatalf("index %d: got=%v want=%v tol=%+v", i, got[i], want[i], tol)
		}
	}
}

func TestBatchedMatMulReferenceAgainstNaive(t *testing.T) {
	backend := NewReferenceCPUBackend()
	cases := []struct {
		name string
		a    []float64
		aDim []int64
		b    []float64
		bDim []int64
	}{
		{"rank3 exact batch", []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, []int64{2, 2, 3}, []float64{1, 0, 0, 1, 1, 1, 2, 0, 0, 2, 1, -1}, []int64{2, 3, 2}},
		{"broadcast batch 1 vs 4", []float64{1, 2, 3, 4, 5, 6}, []int64{1, 2, 3}, []float64{1, 0, 0, 1, 1, 1, 2, 0, 0, 2, 1, -1, 1, 1, 1, 1, 0, 0, 3, 0, 0, 3, 1, 1}, []int64{4, 3, 2}},
		{"rank4 broadcast", []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, []int64{2, 1, 2, 3}, []float64{1, 0, 0, 1, 1, 1}, []int64{3, 2}},
		{"negative and near zero", []float64{-1.5, 0, 2.5, -0.0001, 3, -4, 0.25, -0.25, 1e-9, 5, -6, 7}, []int64{2, 2, 3}, []float64{0.5, -0.5, 1, 0, -2, 2, 0.001, 0, 0, 0.001, 1, -1}, []int64{2, 3, 2}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			want := naiveBatchedMatMul(tc.a, tc.aDim, tc.b, tc.bDim)
			batchOut, ok := broadcastShapeDims(tc.aDim[:len(tc.aDim)-2], tc.bDim[:len(tc.bDim)-2])
			if !ok {
				t.Fatal("case batch dims must broadcast")
			}
			outDims := append(append([]int64{}, batchOut...), tc.aDim[len(tc.aDim)-2], tc.bDim[len(tc.bDim)-1])
			for _, dt := range []dtype.DType{dtype.Float64, dtype.Float32} {
				got := runBatchedMatMul(t, backend, dt, OpMatMul, tc.a, tc.aDim, tc.b, tc.bDim, outDims)
				assertCloseToNaive(t, dt, got, want)
			}
		})
	}
}

func TestBatchedMatMulFusedReluAgainstNaive(t *testing.T) {
	backend := NewReferenceCPUBackend()
	a := []float64{-1, 2, 3, -4, 5, 6, 7, -8, 9, 10, -11, 12}
	b := []float64{1, 0, 0, 1, 1, 1, 2, 0, 0, 2, 1, -1}
	wantRaw := naiveBatchedMatMul(a, []int64{2, 2, 3}, b, []int64{2, 3, 2})
	want := make([]float64, len(wantRaw))
	for i, v := range wantRaw {
		if v > 0 {
			want[i] = v
		}
	}
	got := runBatchedMatMul(t, backend, dtype.Float64, OpFusedMatMulRelu, a, []int64{2, 2, 3}, b, []int64{2, 3, 2}, []int64{2, 2, 2})
	assertCloseToNaive(t, dtype.Float64, got, want)
}

func TestBatchedMatMulShapeErrorsControlled(t *testing.T) {
	backend := NewReferenceCPUBackend()
	spec := KernelSpec{Operation: OpMatMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	cases := []struct {
		name       string
		aDim, bDim []int64
		outDim     []int64
	}{
		{"rank1 input", []int64{3}, []int64{3, 2}, []int64{2}},
		{"inner mismatch", []int64{2, 2, 3}, []int64{2, 4, 2}, []int64{2, 2, 2}},
		{"batch incompatible", []int64{2, 2, 3}, []int64{3, 3, 2}, []int64{3, 2, 2}},
		{"wrong output shape", []int64{2, 2, 3}, []int64{2, 3, 2}, []int64{2, 2, 3}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			na := 1
			for _, d := range tc.aDim {
				na *= int(d)
			}
			nb := 1
			for _, d := range tc.bDim {
				nb *= int(d)
			}
			a := floatArgDT(t, dtype.Float64, make([]float64, na), tc.aDim...)
			b := floatArgDT(t, dtype.Float64, make([]float64, nb), tc.bDim...)
			out := outputArgDT(t, dtype.Float64, tc.outDim...)
			err := Run(context.Background(), backend, spec, Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{out}})
			if !errors.Is(err, errs.ErrUnsupportedBackend) {
				t.Fatalf("got %v, want ErrUnsupportedBackend", err)
			}
		})
	}
}

func TestBatchedMatMulZeroInnerAndEmpty(t *testing.T) {
	backend := NewReferenceCPUBackend()
	// K = 0 batched: output nol [2,2,3].
	got := runBatchedMatMul(t, backend, dtype.Float64, OpMatMul, nil, []int64{2, 2, 0}, nil, []int64{2, 0, 3}, []int64{2, 2, 3})
	for i, v := range got {
		if v != 0 {
			t.Fatalf("zero-inner[%d]=%v want 0", i, v)
		}
	}
	// M = 0: output kosong harus berhasil tanpa output apa pun.
	got = runBatchedMatMul(t, backend, dtype.Float64, OpMatMul, nil, []int64{2, 0, 3}, []float64{1, 2, 3, 4, 5, 6}, []int64{2, 3, 2}, []int64{2, 0, 2})
	if len(got) != 0 {
		t.Fatalf("empty-M output len=%d want 0", len(got))
	}
}

func TestBatchedMatMulSpecialValues(t *testing.T) {
	backend := NewReferenceCPUBackend()
	// NaN pada input menyebar ke seluruh baris hasil akumulasi yang disentuhnya.
	a := []float64{1, math.NaN(), 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
	b := []float64{1, 0, 0, 1, 1, 1, 2, 0, 0, 2, 1, -1}
	want := naiveBatchedMatMul(a, []int64{2, 2, 3}, b, []int64{2, 3, 2})
	got := runBatchedMatMul(t, backend, dtype.Float64, OpMatMul, a, []int64{2, 2, 3}, b, []int64{2, 3, 2}, []int64{2, 2, 2})
	assertCloseToNaive(t, dtype.Float64, got, want)
	if !math.IsNaN(got[0]) || !math.IsNaN(got[1]) {
		t.Fatalf("baris NaN harus menghasilkan NaN, got %v %v", got[0], got[1])
	}
	// Inf * 0 di dalam akumulasi menghasilkan NaN (IEEE), bukan nol.
	aInf := []float64{math.Inf(1), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
	bZeroRow := []float64{0, 2, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0}
	_ = bZeroRow
	wantInf := naiveBatchedMatMul(aInf, []int64{2, 2, 3}, []float64{0, 1, 1, 0, 1, 1, 0, 2, 1, 0, 1, -1}, []int64{2, 3, 2})
	gotInf := runBatchedMatMul(t, backend, dtype.Float64, OpMatMul, aInf, []int64{2, 2, 3}, []float64{0, 1, 1, 0, 1, 1, 0, 2, 1, 0, 1, -1}, []int64{2, 3, 2}, []int64{2, 2, 2})
	assertCloseToNaive(t, dtype.Float64, gotInf, wantInf)
	if !math.IsNaN(gotInf[0]) {
		t.Fatalf("Inf*0 harus menghasilkan NaN, got %v", gotInf[0])
	}
}

func TestBatchedMatMulStridedInput(t *testing.T) {
	backend := NewReferenceCPUBackend()
	// B logis [3,2] disimpan transposed: storage [7,8,9,12,13,14], strides [1,3].
	sh, err := shape.New(3, 2)
	if err != nil {
		t.Fatal(err)
	}
	meta, err := tensor.NewStridedMetadata(dtype.Float64, sh, []int64{1, 3})
	if err != nil {
		t.Fatal(err)
	}
	s, err := storage.NewHeapAllocator().Allocate(context.Background(), 6*8)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Release() })
	stored := []float64{7, 8, 9, 12, 13, 14}
	for i, v := range stored {
		var buf [8]byte
		encodeFloat(dtype.Float64, v, buf[:])
		if _, err := s.WriteAt(buf[:], int64(i*8)); err != nil {
			t.Fatal(err)
		}
	}
	bArg := Argument{Metadata: meta, Storage: s}
	a := floatArgDT(t, dtype.Float64, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 2, 2, 3)
	out := outputArgDT(t, dtype.Float64, 2, 2, 2)
	spec := KernelSpec{Operation: OpMatMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	if err := Run(context.Background(), backend, spec, Invocation{Inputs: []Argument{a, bArg}, Outputs: []Argument{out}}); err != nil {
		t.Fatalf("Run strided: %v", err)
	}
	want := naiveBatchedMatMul([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, []int64{2, 2, 3}, []float64{7, 12, 8, 13, 9, 14}, []int64{3, 2})
	got := readFixture(t, out, 8)
	assertCloseToNaive(t, dtype.Float64, got, want)
}

// rank2OnlyBackend meniru batasan backend BLAS: hanya MatMul rank-2.
type rank2OnlyBackend struct{ ref *ReferenceCPUBackend }

func (f *rank2OnlyBackend) Name() string      { return "fake-rank2-only" }
func (f *rank2OnlyBackend) Kind() BackendKind { return BackendBLAS }
func (f *rank2OnlyBackend) Supports(spec KernelSpec, call Invocation) bool {
	if spec.Operation != OpMatMul || len(call.Inputs) != 2 {
		return false
	}
	for _, in := range call.Inputs {
		if in.Metadata.Shape().Rank() != 2 {
			return false
		}
	}
	return f.ref.Supports(spec, call)
}
func (f *rank2OnlyBackend) Execute(ctx context.Context, spec KernelSpec, call Invocation) error {
	return f.ref.Execute(ctx, spec, call)
}

func TestRegistryBatchedMatMulFallsBackToReference(t *testing.T) {
	ref := NewReferenceCPUBackend()
	reg := NewRegistry()
	fake := &rank2OnlyBackend{ref: ref}
	if err := reg.RegisterKernel(KernelIdentity{Name: fake.Name(), Version: 1, Backend: BackendBLAS, Precedence: KernelPrecedenceOpenBLAS}, fake); err != nil {
		t.Fatal(err)
	}
	if err := reg.RegisterKernel(KernelIdentity{Name: ref.Name(), Version: 1, Backend: BackendReference, Precedence: KernelPrecedenceReference}, ref); err != nil {
		t.Fatal(err)
	}
	spec := KernelSpec{Operation: OpMatMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}

	batchedA := floatArgDT(t, dtype.Float64, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 2, 2, 3)
	batchedB := floatArgDT(t, dtype.Float64, []float64{1, 0, 0, 1, 1, 1, 2, 0, 0, 2, 1, -1}, 2, 3, 2)
	batchedOut := outputArgDT(t, dtype.Float64, 2, 2, 2)
	batchedCall := Invocation{Inputs: []Argument{batchedA, batchedB}, Outputs: []Argument{batchedOut}}
	decision, err := reg.Explain(spec, batchedCall)
	if err != nil {
		t.Fatalf("Explain batched: %v", err)
	}
	if decision.Selected != ref.Name() || !decision.Fallback {
		t.Fatalf("batched decision = %+v, want selected reference with Fallback=true", decision)
	}
	if err := reg.Execute(context.Background(), spec, batchedCall); err != nil {
		t.Fatalf("Execute batched via registry fallback: %v", err)
	}

	rank2A := floatArgDT(t, dtype.Float64, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	rank2B := floatArgDT(t, dtype.Float64, []float64{7, 8, 9, 10, 11, 12}, 3, 2)
	rank2Out := outputArgDT(t, dtype.Float64, 2, 2)
	rank2Call := Invocation{Inputs: []Argument{rank2A, rank2B}, Outputs: []Argument{rank2Out}}
	decision2, err := reg.Explain(spec, rank2Call)
	if err != nil {
		t.Fatalf("Explain rank2: %v", err)
	}
	if decision2.Selected != fake.Name() || decision2.Fallback {
		t.Fatalf("rank2 decision = %+v, want selected fake BLAS without fallback", decision2)
	}
}

func TestCoverageMatrixBatchedMatMulDeclarations(t *testing.T) {
	// TASK_48 menyelaraskan deklarasi coverage SIMD dengan kemampuan registry
	// aktual: SIMD mendeklarasikan MatMul rank-2 contiguous float32/float64
	// sebagai experimental (reference tetap baseline; OpenBLAS tetap deklarasi
	// terpisah dan dipilih lebih dulu saat tersedia oleh registry/selector).
	m := DefaultCPUCoverage()
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		entry, ok := m.Lookup(OpMatMul, dt, tensor.LayoutContiguous, BackendSIMD)
		if !ok || entry.Status != CoverageCPUExperimental {
			t.Fatalf("SIMD MatMul declaration missing for %s: %+v ok=%v", dt, entry, ok)
		}
		entry, ok = m.Lookup(OpMatMul, dt, tensor.LayoutContiguous, BackendBLAS)
		if !ok || entry.Status != CoverageCPUExperimental {
			t.Fatalf("BLAS MatMul declaration missing for %s: %+v ok=%v", dt, entry, ok)
		}
		entry, ok = m.Lookup(OpMatMul, dt, tensor.LayoutContiguous, BackendReference)
		if !ok || entry.Status != CoverageCPUReference {
			t.Fatalf("reference MatMul declaration missing for %s: %+v ok=%v", dt, entry, ok)
		}
	}
}
