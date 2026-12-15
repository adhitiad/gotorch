package compute

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestT48ReferenceNativeFloat32AddSubMulBitIdentical membuktikan backend
// referensi Pure Go untuk float32 add/sub/mul melalui jalur native float32
// (executeElementwiseSameShapeTyped) menghasilkan hasil bit-identical
// dengan aritmetika skalar float32 murni Go. Analisis double-rounding
// T48.1 (docs/internal/audit/TASK_48_REFERENCE_T48.1.md) menjamin
// bit-identitas untuk add/sub/mul; div sengaja tidak diuji di sini.
func TestT48ReferenceNativeFloat32AddSubMulBitIdentical(t *testing.T) {
	ctx := context.Background()
	backend := NewReferenceCPUBackend()
	sizes := []int{0, 1, 2, 3, 7, 8, 9, 31, 32, 33, 63, 64, 65, 100, 127, 128, 1023, 1024, 1025, 4096}
	ops := []string{OpAdd, OpSub, OpMul}
	// Nilai uji mencakup normal, subnormal, Inf, NaN, signed zero.
	for _, n := range sizes {
		for _, op := range ops {
			a := t48Pattern32Slice(n)
			b := t48Pattern32Slice(n)
			dims := []int64{int64(n)}
			argA := t442OffsetArg(t, dtype.Float32, dims, float64sFromFloat32(a), 0)
			argB := t442OffsetArg(t, dtype.Float32, dims, float64sFromFloat32(b), 0)
			out := outputArgDT(t, dtype.Float32, dims...)
			spec := KernelSpec{Operation: op, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
			if err := Run(ctx, backend, spec, Invocation{Inputs: []Argument{argA, argB}, Outputs: []Argument{out}}); err != nil {
				t.Fatalf("Run %s/%s n=%d: %v", op, dtype.Float32, n, err)
			}
			got := t284ReadAll(t, out, dtype.Float32)
			for i := 0; i < n; i++ {
				var want float32
				switch op {
				case OpAdd:
					want = a[i] + b[i]
				case OpSub:
					want = a[i] - b[i]
				case OpMul:
					want = a[i] * b[i]
				}
				if math.Float32bits(float32(got[i])) != math.Float32bits(want) {
					t.Fatalf("%s f32 n=%d i=%d: got=%v (bits=%08x) want=%v (bits=%08x)", op, n, i, float32(got[i]), math.Float32bits(float32(got[i])), want, math.Float32bits(want))
				}
			}
		}
	}
}

// TestT48ReferenceNativeFloat64AddSubMulBitIdentical membuktikan backend
// referensi Pure Go untuk float64 add/sub/mul melalui jalur native float64
// menghasilkan hasil bit-identical dengan aritmetika skalar float64 murni Go.
func TestT48ReferenceNativeFloat64AddSubMulBitIdentical(t *testing.T) {
	ctx := context.Background()
	backend := NewReferenceCPUBackend()
	sizes := []int{0, 1, 2, 3, 7, 8, 9, 31, 32, 33, 63, 64, 65, 100, 127, 128, 1023, 1024, 1025, 4096}
	ops := []string{OpAdd, OpSub, OpMul}
	for _, n := range sizes {
		for _, op := range ops {
			a := t48Pattern64Slice(n)
			b := t48Pattern64Slice(n)
			dims := []int64{int64(n)}
			argA := t442OffsetArg(t, dtype.Float64, dims, a, 0)
			argB := t442OffsetArg(t, dtype.Float64, dims, b, 0)
			out := outputArgDT(t, dtype.Float64, dims...)
			spec := KernelSpec{Operation: op, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
			if err := Run(ctx, backend, spec, Invocation{Inputs: []Argument{argA, argB}, Outputs: []Argument{out}}); err != nil {
				t.Fatalf("Run %s/%s n=%d: %v", op, dtype.Float64, n, err)
			}
			got := t284ReadAll(t, out, dtype.Float64)
			for i := 0; i < n; i++ {
				var want float64
				switch op {
				case OpAdd:
					want = a[i] + b[i]
				case OpSub:
					want = a[i] - b[i]
				case OpMul:
					want = a[i] * b[i]
				}
				if math.Float64bits(got[i]) != math.Float64bits(want) {
					t.Fatalf("%s f64 n=%d i=%d: got=%v (bits=%016x) want=%v (bits=%016x)", op, n, i, got[i], math.Float64bits(got[i]), want, math.Float64bits(want))
				}
			}
		}
	}
}

// TestT48ReferenceFloat32DivCorrectNotBitIdenticalClaim verifikasi float32
// div melalui jalur float64-promosi menghasilkan hasil yang benar dalam
// toleransi default, namun tidak mengklaim bit-identical dengan pembagian
// float32 langsung (double-rounding; lihat audit T48.1).
func TestT48ReferenceFloat32DivCorrectNotBitIdenticalClaim(t *testing.T) {
	ctx := context.Background()
	backend := NewReferenceCPUBackend()
	n := 4096
	a := t48Pattern32Slice(n)
	b := t48Pattern32Slice(n)
	// Pastikan pembagi tidak nol.
	for i := range b {
		if b[i] == 0 {
			b[i] = 1
		}
	}
	dims := []int64{int64(n)}
	argA := t442OffsetArg(t, dtype.Float32, dims, float64sFromFloat32(a), 0)
	argB := t442OffsetArg(t, dtype.Float32, dims, float64sFromFloat32(b), 0)
	out := outputArgDT(t, dtype.Float32, dims...)
	spec := KernelSpec{Operation: OpDiv, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	if err := Run(ctx, backend, spec, Invocation{Inputs: []Argument{argA, argB}, Outputs: []Argument{out}}); err != nil {
		t.Fatalf("Run Div f32 n=%d: %v", n, err)
	}
	got := t284ReadAll(t, out, dtype.Float32)
	tol, _ := DefaultTolerance(OpDiv, dtype.Float32)
	for i := 0; i < n; i++ {
		want := a[i] / b[i]
		if !tol.Close(float64(got[i]), float64(want)) {
			t.Fatalf("div f32 n=%d i=%d: got=%v want=%v", n, i, float32(got[i]), want)
		}
	}
}

// t48Pattern32Slice menghasilkan slice float32 dengan pola yang mencakup
// nilai spesial (NaN, signed zero, Inf, subnormal) pada indeks kecil.
func t48Pattern32Slice(n int) []float32 {
	vals := make([]float32, n)
	for i := range vals {
		v := float32((i%13)-6) * 0.75
		switch i {
		case 1:
			v = float32(math.NaN())
		case 2:
			v = float32(math.Copysign(0, -1))
		case 3:
			v = float32(math.Inf(1))
		case 4:
			v = float32(math.Inf(-1))
		case 5:
			v = float32(1e-40) // subnormal float32
		}
		vals[i] = v
	}
	return vals
}

// t48Pattern64Slice menghasilkan slice float64 dengan pola yang mencakup
// nilai spesial (NaN, signed zero, Inf, subnormal) pada indeks kecil.
func t48Pattern64Slice(n int) []float64 {
	vals := make([]float64, n)
	for i := range vals {
		v := float64((i%13)-6) * 0.75
		switch i {
		case 1:
			v = math.NaN()
		case 2:
			v = math.Copysign(0, -1)
		case 3:
			v = math.Inf(1)
		case 4:
			v = math.Inf(-1)
		case 5:
			v = 1e-320 // subnormal float64
		}
		vals[i] = v
	}
	return vals
}

// float64sFromFloat32 mengonversi []float32 ke []float64 untuk digunakan
// dengan t442OffsetArg yang beroperasi pada float64 logis.
func float64sFromFloat32(vals []float32) []float64 {
	out := make([]float64, len(vals))
	for i, v := range vals {
		out[i] = float64(v)
	}
	return out
}
