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

// Tes diferensial khusus TASK_48 T48.1/T48.2 untuk jalur kernel yang
// diubah (unroll biner, hoist relu, multi-akumulator sum f32):
// ukuran ekor di sekitar lebar vektor dan kelipatan unroll, subslice
// tak sejajar elemen, storage non-direct, dan pemakaian konkuren.
// Tes T442 yang ada sudah menutupi add/sub/mul offset; file ini
// menambahkan unary (relu/neg/exp/log), div, batas unroll reduksi,
// dan konkuren relu/sum.

func t48Pattern32(i int) float32 {
	v := float32((i%13)-6) * 0.75
	switch i {
	case 1:
		return float32(math.NaN())
	case 2:
		return float32(math.Copysign(0, -1))
	case 3:
		return float32(math.Inf(1))
	case 4:
		return float32(math.Inf(-1))
	case 5:
		return float32(1e-40) // subnormal float32
	}
	return v
}

func t48Pattern64(i int) float64 {
	v := float64((i%13)-6) * 0.75
	switch i {
	case 1:
		return math.NaN()
	case 2:
		return math.Copysign(0, -1)
	case 3:
		return math.Inf(1)
	case 4:
		return math.Inf(-1)
	case 5:
		return 1e-320 // subnormal float64
	}
	return v
}

func t48Log32(i int) float32 {
	switch i {
	case 1:
		return 0
	case 2:
		return -1
	case 3:
		return float32(math.Inf(1))
	case 4:
		return float32(math.NaN())
	case 5:
		return float32(1e-40)
	}
	return float32(0.25 + float64(i%9)*0.5)
}

func t48Log64(i int) float64 {
	switch i {
	case 1:
		return 0
	case 2:
		return -1
	case 3:
		return math.Inf(1)
	case 4:
		return math.NaN()
	case 5:
		return 1e-320
	}
	return 0.25 + float64(i%9)*0.5
}

// TestT48SIMDKernelDirectTailsOffsets memanggil fungsi kernel SIMD
// secara langsung (melewati ambang Supports >= 32) pada semua ukuran
// ekor dan offset subslice, dibandingkan aritmetika skalar. Untuk
// reduksi, acuan adalah akumulasi float64 sekuensial seperti
// referensi Pure Go.
func TestT48SIMDKernelDirectTailsOffsets(t *testing.T) {
	_ = t442SIMDBackend(t) // lewati bila SIMD tidak tersedia di host ini
	ctx := context.Background()
	sizes := []int{0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 97, 100, 127, 128, 129, 1000}
	binaryOps := []string{OpAdd, OpSub, OpMul, OpDiv}
	unaryOps := []string{OpNeg, OpReLU, OpExp, OpLog}

	for _, off := range []int{0, 1, 3, 7} {
		for _, n := range sizes {
			// --- float32 ---
			a32 := make([]float32, off+n)
			b32 := make([]float32, off+n)
			dst32 := make([]float32, off+n)
			for i := 0; i < n; i++ {
				a32[off+i] = t48Pattern32(i)
				if unaryNeedsLog(i) {
					a32[off+i] = t48Log32(i)
				}
				b32[off+i] = float32((i%5)-2)*0.5 + 3 // tak pernah nol untuk div
				if i == 1 {
					b32[off+i] = 2
				}
			}
			as, bs, ds := a32[off:], b32[off:], dst32[off:]
			for _, op := range binaryOps {
				if err := simdBinaryFloat32(ctx, ds, as, bs, op); err != nil {
					t.Fatalf("binary f32 %s n=%d off=%d: %v", op, n, off, err)
				}
				tol, _ := DefaultTolerance(op, dtype.Float32)
				for i := 0; i < n; i++ {
					var want float32
					switch op {
					case OpAdd:
						want = as[i] + bs[i]
					case OpSub:
						want = as[i] - bs[i]
					case OpMul:
						want = as[i] * bs[i]
					case OpDiv:
						want = as[i] / bs[i]
					}
					if !tol.Close(float64(ds[i]), float64(want)) {
						t.Fatalf("binary f32 %s n=%d off=%d i=%d: got=%v want=%v", op, n, off, i, ds[i], want)
					}
				}
			}
			for _, op := range unaryOps {
				if err := simdUnaryFloat32(ctx, ds, as, op); err != nil {
					t.Fatalf("unary f32 %s n=%d off=%d: %v", op, n, off, err)
				}
				tol, _ := DefaultTolerance(op, dtype.Float32)
				for i := 0; i < n; i++ {
					var want float32
					src := as[i]
					switch op {
					case OpNeg:
						want = -src
					case OpReLU:
						if math.IsNaN(float64(src)) || src > 0 {
							want = src
						}
					case OpExp:
						want = float32(math.Exp(float64(src)))
					case OpLog:
						want = float32(math.Log(float64(src)))
					}
					if !tol.Close(float64(ds[i]), float64(want)) {
						t.Fatalf("unary f32 %s n=%d off=%d i=%d: got=%v want=%v", op, n, off, i, ds[i], want)
					}
				}
			}
			got32, err := simdReduceSumFloat32(ctx, as)
			if err != nil {
				t.Fatalf("sum f32 n=%d off=%d: %v", n, off, err)
			}
			var want64 float64
			for i := 0; i < n; i++ {
				want64 += float64(as[i])
			}
			if tol, _ := DefaultTolerance(OpSum, dtype.Float32); !tol.Close(float64(got32), float64(float32(want64))) {
				// Pola memuat Inf/NaN pada indeks kecil tercampur:
				// selisih hanya boleh terjadi lewat Inf/NaN itu sendiri.
				if !(math.IsNaN(float64(got32)) || math.IsInf(float64(got32), 0)) {
					t.Fatalf("sum f32 n=%d off=%d: got=%v want=%v", n, off, got32, want64)
				}
			}

			// --- float64 ---
			a64 := make([]float64, off+n)
			b64 := make([]float64, off+n)
			dst64 := make([]float64, off+n)
			for i := 0; i < n; i++ {
				a64[off+i] = t48Pattern64(i)
				if unaryNeedsLog(i) {
					a64[off+i] = t48Log64(i)
				}
				b64[off+i] = float64((i%5)-2)*0.5 + 3
				if i == 1 {
					b64[off+i] = 2
				}
			}
			as64, bs64, ds64 := a64[off:], b64[off:], dst64[off:]
			for _, op := range binaryOps {
				if err := simdBinaryFloat64(ctx, ds64, as64, bs64, op); err != nil {
					t.Fatalf("binary f64 %s n=%d off=%d: %v", op, n, off, err)
				}
				tol, _ := DefaultTolerance(op, dtype.Float64)
				for i := 0; i < n; i++ {
					var want float64
					switch op {
					case OpAdd:
						want = as64[i] + bs64[i]
					case OpSub:
						want = as64[i] - bs64[i]
					case OpMul:
						want = as64[i] * bs64[i]
					case OpDiv:
						want = as64[i] / bs64[i]
					}
					if !tol.Close(ds64[i], want) {
						t.Fatalf("binary f64 %s n=%d off=%d i=%d: got=%v want=%v", op, n, off, i, ds64[i], want)
					}
				}
			}
			for _, op := range unaryOps {
				if err := simdUnaryFloat64(ctx, ds64, as64, op); err != nil {
					t.Fatalf("unary f64 %s n=%d off=%d: %v", op, n, off, err)
				}
				tol, _ := DefaultTolerance(op, dtype.Float64)
				for i := 0; i < n; i++ {
					var want float64
					src := as64[i]
					switch op {
					case OpNeg:
						want = -src
					case OpReLU:
						if math.IsNaN(src) || src > 0 {
							want = src
						}
					case OpExp:
						want = math.Exp(src)
					case OpLog:
						want = math.Log(src)
					}
					if !tol.Close(ds64[i], want) {
						t.Fatalf("unary f64 %s n=%d off=%d i=%d: got=%v want=%v", op, n, off, i, ds64[i], want)
					}
				}
			}
			got64, err := simdReduceSumFloat64(ctx, as64)
			if err != nil {
				t.Fatalf("sum f64 n=%d off=%d: %v", n, off, err)
			}
			want64 = 0
			for i := 0; i < n; i++ {
				want64 += as64[i]
			}
			if tol, _ := DefaultTolerance(OpSum, dtype.Float64); !tol.Close(got64, want64) &&
				!(math.IsNaN(got64) || math.IsInf(got64, 0)) {
				t.Fatalf("sum f64 n=%d off=%d: got=%v want=%v", n, off, got64, want64)
			}
		}
	}
}

// unaryNeedsLog menandai indeks khusus pada slice masukan bersama:
// nilai-nilai itu sekaligus menguji jalur khusus log (0, negatif,
// Inf, NaN, subnormal). Semua acuan skalar dalam tes dihitung dari
// nilai masukan aktual as[i], bukan dari generator pola, sehingga
// substitusi ini konsisten untuk semua operasi.
func unaryNeedsLog(i int) bool { return i >= 1 && i <= 5 }

// TestT48SIMDReluSumOffsetsHidden menjalankan backend (jalur registry
// kernel langsung) untuk relu/neg dan sum/mean pada ukuran batas
// unroll dengan storage sejajar, tak sejajar, dan non-direct.
// Hasil antar jalur storage harus bit-sama; terhadap referensi cukup
// dalam toleransi operasi.
func TestT48SIMDReluSumOffsetsHidden(t *testing.T) {
	backend := t442SIMDBackend(t)
	ctx := context.Background()

	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		width := int64(dtBytes(dt))
		for _, n := range []int{37, 1000} {
			vals := t442Pattern(n, -2) // campuran negatif/positif untuk relu
			dims := []int64{int64(n)}
			for _, op := range []string{OpNeg, OpReLU} {
				spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
				run := func(off int64, hide bool) []float64 {
					arg := t442OffsetArg(t, dt, dims, vals, off)
					out := outputArgDT(t, dt, dims...)
					if hide {
						arg, out = hideDirect(arg), hideDirect(out)
					}
					if err := backend.Execute(ctx, spec, Invocation{Inputs: []Argument{arg}, Outputs: []Argument{out}}); err != nil {
						t.Fatalf("simd %s/%s n=%d off=%d hide=%v: %v", op, dt, n, off, hide, err)
					}
					return t284ReadAll(t, out, dt)
				}
				aligned := run(width, false)
				misaligned := run(2, false)
				hidden := run(0, true)
				refOut := outputArgDT(t, dt, dims...)
				want := t442RunBits(t, dt, op, []Argument{t442OffsetArg(t, dt, dims, vals, 0)}, refOut)
				tol, _ := DefaultTolerance(op, dt)
				for i := range want {
					if !tol.Close(aligned[i], want[i]) {
						t.Fatalf("%s/%s n=%d i=%d: aligned=%v want=%v", op, dt, n, i, aligned[i], want[i])
					}
					if math.Float64bits(aligned[i]) != math.Float64bits(misaligned[i]) ||
						math.Float64bits(aligned[i]) != math.Float64bits(hidden[i]) {
						t.Fatalf("%s/%s n=%d i=%d: jalur storage berbeda bit", op, dt, n, i)
					}
				}
			}
		}

		for _, n := range []int{32, 33, 63, 64, 65, 96, 97, 128, 1000} {
			vals := t442Pattern(n, 1)
			dims := []int64{int64(n)}
			for _, op := range []string{OpSum, OpMean} {
				spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
				run := func(off int64, hide bool) float64 {
					arg := t442OffsetArg(t, dt, dims, vals, off)
					out := outputArgDT(t, dt)
					if hide {
						arg, out = hideDirect(arg), hideDirect(out)
					}
					if err := backend.Execute(ctx, spec, Invocation{Inputs: []Argument{arg}, Outputs: []Argument{out}}); err != nil {
						t.Fatalf("simd %s/%s n=%d off=%d hide=%v: %v", op, dt, n, off, hide, err)
					}
					r := t284ReadAll(t, out, dt)
					if len(r) != 1 {
						t.Fatalf("%s n=%d: keluaran %d nilai, ingin 1", op, n, len(r))
					}
					return r[0]
				}
				aligned := run(width, false)
				misaligned := run(2, false)
				hidden := run(0, true)
				if math.Float64bits(aligned) != math.Float64bits(misaligned) ||
					math.Float64bits(aligned) != math.Float64bits(hidden) {
					t.Fatalf("%s/%s n=%d: aligned=%v misaligned=%v hidden=%v", op, dt, n, aligned, misaligned, hidden)
				}
				refOut := outputArgDT(t, dt)
				want := t442RunBits(t, dt, op, []Argument{t442OffsetArg(t, dt, dims, vals, 0)}, refOut)
				tol, _ := DefaultTolerance(op, dt)
				if !tol.Close(aligned, want[0]) {
					t.Fatalf("%s/%s n=%d: got=%v want=%v", op, dt, n, aligned, want[0])
				}
			}
		}
	}
}

// TestT48SIMDConcurrentReluSum menjalankan relu dan sum backend SIMD
// yang sama dari banyak goroutine (storage per goroutine, view input
// hanya dibaca). Hasil harus bit-sama dengan eksekusi tunggal.
func TestT48SIMDConcurrentReluSum(t *testing.T) {
	backend := NewSIMDCPUBackendWithWorkers(4)
	if backend == nil {
		t.Skip("SIMD backend unavailable on this host/build")
	}
	ctx := context.Background()
	const n = 4096
	dims := []int64{int64(n)}
	vals := t442Pattern(n, -2)

	runRelu := func() []float64 {
		arg := t442OffsetArg(t, dtype.Float32, dims, vals, 4)
		out := outputArgDT(t, dtype.Float32, dims...)
		spec := KernelSpec{Operation: OpReLU, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
		if err := backend.Execute(ctx, spec, Invocation{Inputs: []Argument{arg}, Outputs: []Argument{out}}); err != nil {
			t.Fatal(err)
		}
		return t284ReadAll(t, out, dtype.Float32)
	}
	runSum := func() float64 {
		arg := t442OffsetArg(t, dtype.Float32, dims, vals, 4)
		out := outputArgDT(t, dtype.Float32)
		spec := KernelSpec{Operation: OpSum, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
		if err := backend.Execute(ctx, spec, Invocation{Inputs: []Argument{arg}, Outputs: []Argument{out}}); err != nil {
			t.Fatal(err)
		}
		return t284ReadAll(t, out, dtype.Float32)[0]
	}
	wantRelu := runRelu()
	wantSum := runSum()

	const goroutines = 8
	const iters = 10
	var wg sync.WaitGroup
	errs := make(chan string, goroutines)
	for g := 0; g < goroutines; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for it := 0; it < iters; it++ {
				if g%2 == 0 {
					got := runRelu()
					for i := range wantRelu {
						if math.Float64bits(got[i]) != math.Float64bits(wantRelu[i]) {
							errs <- "concurrent relu bits differ"
							return
						}
					}
				} else if math.Float64bits(runSum()) != math.Float64bits(wantSum) {
					errs <- "concurrent sum bits differ"
					return
				}
			}
		}(g)
	}
	wg.Wait()
	close(errs)
	for msg := range errs {
		t.Fatal(msg)
	}
}
