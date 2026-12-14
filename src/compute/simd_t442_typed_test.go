//go:build goexperiment.simd && (amd64 || arm64)

package compute

import (
	"context"
	"math"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func t442SIMDBackend(t *testing.T) Backend {
	t.Helper()
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD backend unavailable on this host/build")
	}
	return backend
}

// TestT442SIMDViewOffsetsDifferential membuktikan jalur view bertipe SIMD
// (offset sejajar) dan jalur decode lama (offset tak sejajar, storage
// non-direct) menghasilkan nilai yang sama dengan referensi Pure Go, dan
// bit-sama satu sama lain karena kernel yang sama membaca nilai yang sama.
func TestT442SIMDViewOffsetsDifferential(t *testing.T) {
	backend := t442SIMDBackend(t)
	ctx := context.Background()
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		width := int64(dtBytes(dt))
		for _, n := range []int{37, 4096} {
			a := t442Pattern(n, 1)
			b := t442Pattern(n, 2)
			dims := []int64{int64(n)}
			for _, op := range []string{OpAdd, OpSub, OpMul} {
				spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
				run := func(off int64, hide bool) ([]float64, []float64) {
					argA := t442OffsetArg(t, dt, dims, a, off)
					argB := t442OffsetArg(t, dt, dims, b, off)
					out := outputArgDT(t, dt, dims...)
					if hide {
						argA, argB, out = hideDirect(argA), hideDirect(argB), hideDirect(out)
					}
					call := Invocation{Inputs: []Argument{argA, argB}, Outputs: []Argument{out}}
					if err := backend.Execute(ctx, spec, call); err != nil {
						t.Fatalf("simd %s/%s off=%d hide=%v: %v", op, dt, off, hide, err)
					}
					simdOut := t284ReadAll(t, out, dt)
					// Acuan referensi pada argumen offset-0 yang sama.
					refA := t442OffsetArg(t, dt, dims, a, 0)
					refB := t442OffsetArg(t, dt, dims, b, 0)
					refOut := outputArgDT(t, dt, dims...)
					if err := Run(ctx, NewReferenceCPUBackend(), spec, Invocation{Inputs: []Argument{refA, refB}, Outputs: []Argument{refOut}}); err != nil {
						t.Fatal(err)
					}
					return simdOut, t284ReadAll(t, refOut, dt)
				}
				tol, ok := DefaultTolerance(op, dt)
				if !ok {
					t.Fatalf("missing tolerance %s/%s", op, dt)
				}
				aligned, want := run(width, false)
				misaligned, _ := run(2, false)
				hidden, _ := run(0, true)
				for i := range want {
					if !tol.Close(aligned[i], want[i]) || !tol.Close(misaligned[i], want[i]) || !tol.Close(hidden[i], want[i]) {
						t.Fatalf("%s/%s n=%d index %d: aligned=%v misaligned=%v hidden=%v want=%v", op, dt, n, i, aligned[i], misaligned[i], hidden[i], want[i])
					}
					if math.Float64bits(aligned[i]) != math.Float64bits(misaligned[i]) || math.Float64bits(aligned[i]) != math.Float64bits(hidden[i]) {
						t.Fatalf("%s/%s n=%d index %d: jalur view/decode berbeda bit", op, dt, n, i)
					}
				}
			}
		}
	}
}

// TestT442SIMDReductionMatMulTypedOffsets memeriksa jalur view pada
// reduksi dan matmul SIMD: hasil sejajar-taksejajar bit-sama (kernel dan
// nilai identik), dan sama dengan referensi dalam toleransi operasi.
func TestT442SIMDReductionMatMulTypedOffsets(t *testing.T) {
	backend := t442SIMDBackend(t)
	ctx := context.Background()

	// Reduksi sum n=100 (di atas ambang SIMD 32).
	vals := t442Pattern(100, 1)
	sumSpec := KernelSpec{Operation: OpSum, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	runSum := func(off int64, hide bool) []float64 {
		arg := t442OffsetArg(t, dtype.Float32, []int64{100}, vals, off)
		out := outputArgDT(t, dtype.Float32)
		if hide {
			arg, out = hideDirect(arg), hideDirect(out)
		}
		if err := backend.Execute(ctx, sumSpec, Invocation{Inputs: []Argument{arg}, Outputs: []Argument{out}}); err != nil {
			t.Fatalf("simd sum off=%d hide=%v: %v", off, hide, err)
		}
		return t284ReadAll(t, out, dtype.Float32)
	}
	aligned := runSum(4, false)
	misaligned := runSum(2, false)
	hidden := runSum(0, true)
	if math.Float64bits(aligned[0]) != math.Float64bits(misaligned[0]) || math.Float64bits(aligned[0]) != math.Float64bits(hidden[0]) {
		t.Fatalf("sum typed bit differ: aligned=%v misaligned=%v hidden=%v", aligned, misaligned, hidden)
	}

	// Matmul f32 8x4 @ 4x8 -> 8x8 (64 elemen keluaran, di atas ambang).
	aVals := t442Pattern(32, 1)
	bVals := t442Pattern(32, 2)
	mmSpec := KernelSpec{Operation: OpMatMul, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	runMM := func(off int64, hide bool) []float64 {
		argA := t442OffsetArg(t, dtype.Float32, []int64{8, 4}, aVals, off)
		argB := t442OffsetArg(t, dtype.Float32, []int64{4, 8}, bVals, off)
		out := outputArgDT(t, dtype.Float32, 8, 8)
		if hide {
			argA, argB, out = hideDirect(argA), hideDirect(argB), hideDirect(out)
		}
		if err := backend.Execute(ctx, mmSpec, Invocation{Inputs: []Argument{argA, argB}, Outputs: []Argument{out}}); err != nil {
			t.Fatalf("simd matmul off=%d hide=%v: %v", off, hide, err)
		}
		return t284ReadAll(t, out, dtype.Float32)
	}
	alignedMM := runMM(4, false)
	misalignedMM := runMM(2, false)
	tol, ok := DefaultTolerance(OpMatMul, dtype.Float32)
	if !ok {
		t.Fatal("missing matmul tolerance")
	}
	// Acuan referensi.
	refOut := outputArgDT(t, dtype.Float32, 8, 8)
	refCall := Invocation{
		Inputs:  []Argument{t442OffsetArg(t, dtype.Float32, []int64{8, 4}, aVals, 0), t442OffsetArg(t, dtype.Float32, []int64{4, 8}, bVals, 0)},
		Outputs: []Argument{refOut},
	}
	if err := Run(ctx, NewReferenceCPUBackend(), mmSpec, refCall); err != nil {
		t.Fatal(err)
	}
	wantMM := t284ReadAll(t, refOut, dtype.Float32)
	for i := range wantMM {
		if math.Float64bits(alignedMM[i]) != math.Float64bits(misalignedMM[i]) {
			t.Fatalf("matmul typed bit differ at %d", i)
		}
		if !tol.Close(alignedMM[i], wantMM[i]) {
			t.Fatalf("matmul index %d: got=%v want=%v", i, alignedMM[i], wantMM[i])
		}
	}
}

// TestT442SIMDConcurrentTypedViews menjalankan backend SIMD yang sama dari
// banyak goroutine dengan argumen offset sejajar yang berbeda-beda. View
// input hanya dibaca dan setiap goroutine memiliki storage sendiri, jadi
// hasil harus bit-sama dengan eksekusi tunggal.
func TestT442SIMDConcurrentTypedViews(t *testing.T) {
	backend := NewSIMDCPUBackendWithWorkers(4)
	if backend == nil {
		t.Skip("SIMD backend unavailable on this host/build")
	}
	ctx := context.Background()
	n := 4096
	dims := []int64{int64(n)}
	spec := KernelSpec{Operation: OpAdd, DType: dtype.Float32, Layout: tensor.LayoutContiguous}

	// Acuan tunggal.
	runOnce := func(seed float64) []float64 {
		argA := t442OffsetArg(t, dtype.Float32, dims, t442Pattern(n, seed), 4)
		argB := t442OffsetArg(t, dtype.Float32, dims, t442Pattern(n, seed+10), 4)
		out := outputArgDT(t, dtype.Float32, dims...)
		if err := backend.Execute(ctx, spec, Invocation{Inputs: []Argument{argA, argB}, Outputs: []Argument{out}}); err != nil {
			t.Fatal(err)
		}
		return t284ReadAll(t, out, dtype.Float32)
	}
	want := runOnce(1)

	const goroutines = 8
	const iters = 10
	var wg sync.WaitGroup
	errs := make(chan string, goroutines)
	for g := 0; g < goroutines; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for it := 0; it < iters; it++ {
				got := runOnce(1)
				for i := range want {
					if math.Float64bits(got[i]) != math.Float64bits(want[i]) {
						errs <- "concurrent result bits differ"
						return
					}
				}
			}
		}()
	}
	wg.Wait()
	close(errs)
	for msg := range errs {
		t.Fatal(msg)
	}
}
