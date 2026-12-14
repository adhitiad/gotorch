package compute

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// t442OffsetArg membangun Argument contiguous dengan nilai logis pada
// offset byte tertentu di dalam storage heap. Offset 4/8 menguji jalur view
// bertipe yang sejajar; offset 2 memaksa fallback decode untuk float32 dan
// float64. Hasil harus identik bit-per-bit pada semua jalur.
func t442OffsetArg(t *testing.T, dt dtype.DType, dims []int64, logical []float64, byteOffset int64) Argument {
	t.Helper()
	sh, err := shape.New(dims...)
	if err != nil {
		t.Fatal(err)
	}
	meta, err := tensor.NewMetadata(dt, sh)
	if err != nil {
		t.Fatal(err)
	}
	numel, err := meta.Numel()
	if err != nil {
		t.Fatal(err)
	}
	if int64(len(logical)) != numel {
		t.Fatalf("logical len %d != numel %d", len(logical), numel)
	}
	width := int64(dtBytes(dt))
	backing, err := storage.NewHeapAllocator().Allocate(context.Background(), byteOffset+numel*width)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = backing.Release() })
	arg := Argument{Metadata: meta, Storage: backing, Offset: byteOffset}
	raw := make([]byte, width)
	for i, v := range logical {
		encodeFloat(dt, v, raw)
		if _, err := backing.WriteAt(raw, byteOffset+int64(i)*width); err != nil {
			t.Fatal(err)
		}
	}
	return arg
}

func t442Pattern(n int, seed float64) []float64 {
	vals := make([]float64, n)
	for i := range vals {
		vals[i] = seed + float64((i%31)-15)/32
	}
	return vals
}

func t442RunBits(t *testing.T, dt dtype.DType, op string, inputs []Argument, out Argument) []float64 {
	t.Helper()
	spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
	if err := Run(context.Background(), NewReferenceCPUBackend(), spec, Invocation{Inputs: inputs, Outputs: []Argument{out}}); err != nil {
		t.Fatalf("Run %s/%s: %v", op, dt, err)
	}
	return t284ReadAll(t, out, dt)
}

// TestT442TypedReductionOffsetsBitIdentical membuktikan akumulasi reduksi
// view bertipe (offset sejajar) dan jalur staging lama (offset tak sejajar
// dan storage non-direct) menghasilkan bit yang sama persis, termasuk
// ukuran kosong, ekor tak penuh, dan batas chunk konteks.
func TestT442TypedReductionOffsetsBitIdentical(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		width := int64(dtBytes(dt))
		for _, n := range []int{0, 1, 37, 1025} {
			vals := t442Pattern(n, 1)
			for _, op := range []string{OpSum, OpMean} {
				if op == OpMean && n == 0 {
					continue
				}
				run := func(arg Argument) []float64 {
					out := outputArgDT(t, dt)
					return t442RunBits(t, dt, op, []Argument{arg}, out)
				}
				base := run(t442OffsetArg(t, dt, []int64{int64(n)}, vals, 0))
				aligned := run(t442OffsetArg(t, dt, []int64{int64(n)}, vals, width))
				misaligned := run(t442OffsetArg(t, dt, []int64{int64(n)}, vals, 2))
				hidden := run(hideDirect(t442OffsetArg(t, dt, []int64{int64(n)}, vals, 0)))
				t284AssertBitsEqual(t, "aligned", aligned, base)
				t284AssertBitsEqual(t, "misaligned", misaligned, base)
				t284AssertBitsEqual(t, "non-direct", hidden, base)
			}
		}
	}
}

// TestT442TypedElementwiseOffsetsBitIdentical membuktikan jalur typed
// same-shape (offset sejajar) dan jalur decode lama (offset tak sejajar,
// storage non-direct) bit-sama, dan kasus broadcast tetap benar lewat loop
// umum.
func TestT442TypedElementwiseOffsetsBitIdentical(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		width := int64(dtBytes(dt))
		for _, n := range []int{37, 4096} {
			a := t442Pattern(n, 1)
			b := t442Pattern(n, 2)
			dims := []int64{int64(n)}
			for _, op := range []string{OpAdd, OpMul} {
				run := func(offA, offB int64, hide bool) []float64 {
					argA := t442OffsetArg(t, dt, dims, a, offA)
					argB := t442OffsetArg(t, dt, dims, b, offB)
					if hide {
						argA, argB = hideDirect(argA), hideDirect(argB)
					}
					return t442RunBits(t, dt, op, []Argument{argA, argB}, outputArgDT(t, dt, dims...))
				}
				base := run(0, 0, false)
				t284AssertBitsEqual(t, "aligned", run(width, width, false), base)
				t284AssertBitsEqual(t, "misaligned", run(2, 2, false), base)
				t284AssertBitsEqual(t, "non-direct", run(0, 0, true), base)
			}
			// Unary relu same-shape.
			runRelu := func(off int64, hide bool) []float64 {
				arg := t442OffsetArg(t, dt, dims, a, off)
				if hide {
					arg = hideDirect(arg)
				}
				return t442RunBits(t, dt, OpReLU, []Argument{arg}, outputArgDT(t, dt, dims...))
			}
			baseRelu := runRelu(0, false)
			t284AssertBitsEqual(t, "relu aligned", runRelu(width, false), baseRelu)
			t284AssertBitsEqual(t, "relu misaligned", runRelu(2, false), baseRelu)
			t284AssertBitsEqual(t, "relu non-direct", runRelu(0, true), baseRelu)

			// Broadcast: input kedua rank-0 (satu nilai), bukan same-shape.
			scalar := t442OffsetArg(t, dt, []int64{}, []float64{2}, width)
			argA := t442OffsetArg(t, dt, dims, a, 2)
			got := t442RunBits(t, dt, OpAdd, []Argument{argA, scalar}, outputArgDT(t, dt, dims...))
			want := make([]float64, n)
			for i := range want {
				want[i] = a[i] + 2
			}
			// Nilai pola eksak biner, tetapi untuk float32 hasil dibulatkan
			// ke float32 oleh encode; hitung acuan lewat pembulatan yang sama.
			if dt == dtype.Float32 {
				for i := range want {
					want[i] = float64(float32(want[i]))
				}
			}
			t284AssertBitsEqual(t, "broadcast", got, want)
		}
	}
}

// TestT442TypedElementwiseWorkersDeterministic memastikan partisi chunk
// parallelFor pada jalur typed tetap bit-sama dengan eksekusi worker=1
// pada pemakaian berulang.
func TestT442TypedElementwiseWorkersDeterministic(t *testing.T) {
	n := 4096
	a := t442Pattern(n, 1)
	b := t442Pattern(n, 2)
	dims := []int64{int64(n)}
	spec := KernelSpec{Operation: OpAdd, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	runWith := func(workers int) []float64 {
		argA := t442OffsetArg(t, dtype.Float64, dims, a, 8)
		argB := t442OffsetArg(t, dtype.Float64, dims, b, 8)
		out := outputArgDT(t, dtype.Float64, dims...)
		backend := NewReferenceCPUBackendWithWorkers(workers)
		if err := Run(context.Background(), backend, spec, Invocation{Inputs: []Argument{argA, argB}, Outputs: []Argument{out}}); err != nil {
			t.Fatal(err)
		}
		return t284ReadAll(t, out, dtype.Float64)
	}
	want := runWith(1)
	for iter := 0; iter < 3; iter++ {
		got := runWith(4)
		if len(got) != len(want) {
			t.Fatalf("len got=%d want=%d", len(got), len(want))
		}
		for i := range want {
			if math.Float64bits(got[i]) != math.Float64bits(want[i]) {
				t.Fatalf("workers=4 iter %d index %d bits differ", iter, i)
			}
		}
	}
}
