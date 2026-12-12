//go:build goexperiment.simd && amd64

package compute

import (
	"context"
	"math"
	"testing"
)

func TestSIMDExpFloat32FiniteRangeAndSubnormal(t *testing.T) {
	ctx := context.Background()
	a := []float32{88.5, -100, 0, 1, 2, 3, 4, 5}
	dst := make([]float32, len(a))
	if err := simdUnaryFloat32(ctx, dst, a, OpExp); err != nil {
		t.Fatal(err)
	}
	wantHi := float32(math.Exp(88.5))
	if math.IsInf(float64(dst[0]), 0) || math.IsNaN(float64(dst[0])) {
		t.Fatalf("exp(88.5) = %v, want finite %v", dst[0], wantHi)
	}
	if rel := math.Abs(float64(dst[0]-wantHi)) / float64(wantHi); rel > 1e-4 {
		t.Fatalf("exp(88.5) = %v, want %v (rel %g)", dst[0], wantHi, rel)
	}
	wantLo := float32(math.Exp(-100))
	if dst[1] <= 0 {
		t.Fatalf("exp(-100) = %v, want positive subnormal %v", dst[1], wantLo)
	}
	if ratio := float64(dst[1]) / float64(wantLo); ratio < 0.8 || ratio > 1.25 {
		t.Fatalf("exp(-100) = %v, want %v (ratio %g)", dst[1], wantLo, ratio)
	}
}

func TestSIMDLogSubnormalInputsMatchScalar(t *testing.T) {
	ctx := context.Background()
	a32 := []float32{1e-40, 1, 2, 3, 4, 5, 6, 7}
	dst32 := make([]float32, len(a32))
	if err := simdUnaryFloat32(ctx, dst32, a32, OpLog); err != nil {
		t.Fatal(err)
	}
	want32 := float32(math.Log(float64(a32[0])))
	if math.Abs(float64(dst32[0]-want32)) > 0.01 {
		t.Fatalf("log32(subnormal 1e-40) = %v, want %v", dst32[0], want32)
	}

	a64 := []float64{5e-324, 1, 2, 3}
	dst64 := make([]float64, len(a64))
	if err := simdUnaryFloat64(ctx, dst64, a64, OpLog); err != nil {
		t.Fatal(err)
	}
	want64 := math.Log(a64[0])
	if math.Abs(dst64[0]-want64) > 0.01 {
		t.Fatalf("log64(min subnormal) = %v, want %v", dst64[0], want64)
	}
}
