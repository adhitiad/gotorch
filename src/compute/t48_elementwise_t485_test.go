//go:build goexperiment.simd && amd64

package compute

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// tesDiferensialT485 menjalankan backend SIMD dan reference Pure Go pada
// invocasi yang sama, lalu membandingkan hasil bit-per-bit. Ukuran di bawah
// simdMinElements (32) di-skip karena SIMD backend fallback ke referensi.
func tesDiferensialT485(t *testing.T, simd, ref Backend, spec KernelSpec, argA, argB, argUnary, out, outRef Argument, isBinary bool, n int64) {
	t.Helper()
	ctx := context.Background()
	supportsInputs := []Argument{argA}
	if isBinary {
		supportsInputs = []Argument{argA, argB}
	}
	if !simd.Supports(spec, Invocation{Inputs: supportsInputs, Outputs: []Argument{out}}) {
		t.Skipf("SIMD backend does not support %s/%s n=%d", spec.Operation, spec.DType, n)
	}
	if isBinary {
		if err := Run(ctx, simd, spec, Invocation{Inputs: []Argument{argA, argB}, Outputs: []Argument{out}}); err != nil {
			t.Fatalf("SIMD %s %s n=%d: %v", spec.Operation, spec.DType, n, err)
		}
		if err := Run(ctx, ref, spec, Invocation{Inputs: []Argument{argA, argB}, Outputs: []Argument{outRef}}); err != nil {
			t.Fatalf("Ref %s %s n=%d: %v", spec.Operation, spec.DType, n, err)
		}
	} else {
		if err := Run(ctx, simd, spec, Invocation{Inputs: []Argument{argUnary}, Outputs: []Argument{out}}); err != nil {
			t.Fatalf("SIMD %s %s n=%d: %v", spec.Operation, spec.DType, n, err)
		}
		if err := Run(ctx, ref, spec, Invocation{Inputs: []Argument{argUnary}, Outputs: []Argument{outRef}}); err != nil {
			t.Fatalf("Ref %s %s n=%d: %v", spec.Operation, spec.DType, n, err)
		}
	}
	got := t284ReadAll(t, out, spec.DType)
	want := t284ReadAll(t, outRef, spec.DType)
	count := int64(1)
	if spec.Operation != OpSum {
		count = n
	}
	for i := int64(0); i < count; i++ {
		var gBits, wBits uint64
		switch spec.DType {
		case dtype.Float32:
			gBits = uint64(math.Float32bits(float32(got[i])))
			wBits = uint64(math.Float32bits(float32(want[i])))
		case dtype.Float64:
			gBits = math.Float64bits(got[i])
			wBits = math.Float64bits(want[i])
		}
		if gBits != wBits {
			t.Fatalf("%s %s n=%d i=%d: got=%v (bits=%016x) want=%v (bits=%016x)", spec.Operation, spec.DType, n, i, got[i], gBits, want[i], wBits)
		}
	}
}

// tesArgNol membuat Argument nol untuk operasi unary saat isBinary=true.
func tesArgNolT485(t *testing.T, dt dtype.DType, dims []int64) Argument {
	t.Helper()
	return outputArgDT(t, dt, dims...)
}

// TestT48ElementwiseAddFloat32BitIdentical verifikasi SIMD add float32
// bit-identical dengan referensi Pure Go di seluruh ukuran, tail, dan nilai
// spesial (NaN, signed zero, Inf, subnormal).
func TestT48ElementwiseAddFloat32BitIdentical(t *testing.T) {
	simd := NewSIMDCPUBackend()
	if simd == nil {
		t.Skip("SIMD backend unavailable")
	}
	ref := NewReferenceCPUBackend()
	spec := KernelSpec{Operation: OpAdd, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	sizes := []int64{32, 33, 63, 64, 65, 100, 127, 128, 1023, 1024, 1025, 4096}
	for _, n := range sizes {
		a := tesNilaiSpesialT485Float32(int(n))
		b := tesNilaiSpesialT485Float32(int(n))
		dims := []int64{n}
		argA := t442OffsetArg(t, dtype.Float32, dims, float64sFromFloat32(a), 0)
		argB := t442OffsetArg(t, dtype.Float32, dims, float64sFromFloat32(b), 0)
		out := outputArgDT(t, dtype.Float32, dims...)
		outRef := outputArgDT(t, dtype.Float32, dims...)
		tesDiferensialT485(t, simd, ref, spec, argA, argB, argA, out, outRef, true, n)
	}
}

// TestT48ElementwiseReluFloat32BitIdentical verifikasi SIMD relu float32
// bit-identical dengan referensi Pure Go.
func TestT48ElementwiseReluFloat32BitIdentical(t *testing.T) {
	simd := NewSIMDCPUBackend()
	if simd == nil {
		t.Skip("SIMD backend unavailable")
	}
	ref := NewReferenceCPUBackend()
	spec := KernelSpec{Operation: OpReLU, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	sizes := []int64{32, 33, 63, 64, 65, 100, 127, 128, 1023, 1024, 1025, 4096}
	for _, n := range sizes {
		a := tesNilaiSpesialT485Float32(int(n))
		dims := []int64{n}
		argA := t442OffsetArg(t, dtype.Float32, dims, float64sFromFloat32(a), 0)
		out := outputArgDT(t, dtype.Float32, dims...)
		outRef := outputArgDT(t, dtype.Float32, dims...)
		tesDiferensialT485(t, simd, ref, spec, argA, tesArgNolT485(t, dtype.Float32, dims), argA, out, outRef, false, n)
	}
}

// TestT48ElementwiseAddFloat64BitIdentical verifikasi SIMD add float64
// bit-identical dengan referensi Pure Go.
func TestT48ElementwiseAddFloat64BitIdentical(t *testing.T) {
	simd := NewSIMDCPUBackend()
	if simd == nil {
		t.Skip("SIMD backend unavailable")
	}
	ref := NewReferenceCPUBackend()
	spec := KernelSpec{Operation: OpAdd, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	sizes := []int64{32, 33, 63, 64, 65, 100, 127, 128, 1023, 1024, 1025, 4096}
	for _, n := range sizes {
		a := tesNilaiSpesialT485Float64(int(n))
		b := tesNilaiSpesialT485Float64(int(n))
		dims := []int64{n}
		argA := t442OffsetArg(t, dtype.Float64, dims, a, 0)
		argB := t442OffsetArg(t, dtype.Float64, dims, b, 0)
		out := outputArgDT(t, dtype.Float64, dims...)
		outRef := outputArgDT(t, dtype.Float64, dims...)
		tesDiferensialT485(t, simd, ref, spec, argA, argB, argA, out, outRef, true, n)
	}
}

// TestT48ElementwiseReluFloat64BitIdentical verifikasi SIMD relu float64
// bit-identical dengan referensi Pure Go.
func TestT48ElementwiseReluFloat64BitIdentical(t *testing.T) {
	simd := NewSIMDCPUBackend()
	if simd == nil {
		t.Skip("SIMD backend unavailable")
	}
	ref := NewReferenceCPUBackend()
	spec := KernelSpec{Operation: OpReLU, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	sizes := []int64{32, 33, 63, 64, 65, 100, 127, 128, 1023, 1024, 1025, 4096}
	for _, n := range sizes {
		a := tesNilaiSpesialT485Float64(int(n))
		dims := []int64{n}
		argA := t442OffsetArg(t, dtype.Float64, dims, a, 0)
		out := outputArgDT(t, dtype.Float64, dims...)
		outRef := outputArgDT(t, dtype.Float64, dims...)
		tesDiferensialT485(t, simd, ref, spec, argA, tesArgNolT485(t, dtype.Float64, dims), argA, out, outRef, false, n)
	}
}

// TestT48ElementwiseSumFloat32BitIdentical verifikasi SIMD sum float32
// bit-identical dengan referensi Pure Go.
func TestT48ElementwiseSumFloat32BitIdentical(t *testing.T) {
	simd := NewSIMDCPUBackend()
	if simd == nil {
		t.Skip("SIMD backend unavailable")
	}
	ref := NewReferenceCPUBackend()
	spec := KernelSpec{Operation: OpSum, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	sizes := []int64{32, 33, 63, 64, 65, 100, 127, 128, 1023, 1024, 1025, 4096}
	for _, n := range sizes {
		a := tesNilaiSpesialT485Float32(int(n))
		dims := []int64{n}
		argA := t442OffsetArg(t, dtype.Float32, dims, float64sFromFloat32(a), 0)
		out := outputArgDT(t, dtype.Float32)
		outRef := outputArgDT(t, dtype.Float32)
		tesDiferensialT485(t, simd, ref, spec, argA, tesArgNolT485(t, dtype.Float32, dims), argA, out, outRef, false, n)
	}
}

// TestT48ElementwiseSumFloat64BitIdentical verifikasi SIMD sum float64
// bit-identical dengan referensi Pure Go.
func TestT48ElementwiseSumFloat64BitIdentical(t *testing.T) {
	simd := NewSIMDCPUBackend()
	if simd == nil {
		t.Skip("SIMD backend unavailable")
	}
	ref := NewReferenceCPUBackend()
	spec := KernelSpec{Operation: OpSum, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	sizes := []int64{32, 33, 63, 64, 65, 100, 127, 128, 1023, 1024, 1025, 4096}
	for _, n := range sizes {
		a := tesNilaiSpesialT485Float64(int(n))
		dims := []int64{n}
		argA := t442OffsetArg(t, dtype.Float64, dims, a, 0)
		out := outputArgDT(t, dtype.Float64)
		outRef := outputArgDT(t, dtype.Float64)
		tesDiferensialT485(t, simd, ref, spec, argA, tesArgNolT485(t, dtype.Float64, dims), argA, out, outRef, false, n)
	}
}

// tesNilaiSpesialT485Float32 menghasilkan slice float32 dengan nilai spesial
// (NaN, -0, Inf, subnormal) pada indeks kecil.
func tesNilaiSpesialT485Float32(n int) []float32 {
	vals := make([]float32, n)
	for i := range vals {
		v := float32((i%13)-6) * 0.75
		switch i {
		case 0:
			v = float32(math.NaN())
		case 1:
			v = float32(math.Copysign(0, -1))
		case 2:
			v = float32(math.Inf(1))
		case 3:
			v = float32(math.Inf(-1))
		case 4:
			v = float32(1e-40) // subnormal float32
		}
		vals[i] = v
	}
	return vals
}

// tesNilaiSpesialT485Float64 menghasilkan slice float64 dengan nilai spesial
// (NaN, -0, Inf, subnormal) pada indeks kecil.
func tesNilaiSpesialT485Float64(n int) []float64 {
	vals := make([]float64, n)
	for i := range vals {
		v := float64((i%13)-6) * 0.75
		switch i {
		case 0:
			v = math.NaN()
		case 1:
			v = math.Copysign(0, -1)
		case 2:
			v = math.Inf(1)
		case 3:
			v = math.Inf(-1)
		case 4:
			v = 1e-320 // subnormal float64
		}
		vals[i] = v
	}
	return vals
}
