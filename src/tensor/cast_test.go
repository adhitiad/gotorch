package tensor

import (
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestCastSameDTypeReturnsCopy(t *testing.T) {
	src, err := From([]float32{1, 2, 3}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	out, err := Cast(src, dtype.Float32)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	if out == src {
		t.Fatal("Cast should return a new tensor")
	}
	got, err := Read[float32](out)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{1, 2, 3}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("got=%v want=%v", got, want)
		}
	}
	if err := Set[float32](out, 9, 0); err != nil {
		t.Fatal(err)
	}
	orig, err := At[float32](src, 0)
	if err != nil || orig != 1 {
		t.Fatalf("source mutated: got=%v err=%v", orig, err)
	}
}

func TestCastFloat32Float64(t *testing.T) {
	src, err := From([]float32{1.5, -2.25, 0}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	out, err := Cast(src, dtype.Float64)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	got, err := Read[float64](out)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{1.5, -2.25, 0}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("got=%v want=%v", got, want)
		}
	}
	back, err := Cast(out, dtype.Float32)
	if err != nil {
		t.Fatal(err)
	}
	defer back.Close()
	got32, err := Read[float32](back)
	if err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if got32[i] != float32(want[i]) {
			t.Fatalf("got=%v want=%v", got32, want)
		}
	}
}

func TestCastFloatToIntSaturating(t *testing.T) {
	src, err := From([]float64{math.NaN(), math.Inf(1), math.Inf(-1), 127.9, -128.9, 42.2}, 6)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	out, err := Cast(src, dtype.Int8)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	got, err := Read[int8](out)
	if err != nil {
		t.Fatal(err)
	}
	want := []int8{0, 127, -128, 127, -128, 42}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("idx=%d got=%v want=%v", i, got, want)
		}
	}
}

func TestCastFloat16BFloat16RoundTrip(t *testing.T) {
	src, err := From([]float32{0, 1, -2.5, 65504}, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	f16, err := Cast(src, dtype.Float16)
	if err != nil {
		t.Fatal(err)
	}
	defer f16.Close()
	back, err := Cast(f16, dtype.Float32)
	if err != nil {
		t.Fatal(err)
	}
	defer back.Close()
	got, err := Read[float32](back)
	if err != nil {
		t.Fatal(err)
	}
	wantF16 := []float32{0, 1, -2.5, 65504}
	for i := range wantF16 {
		if got[i] != wantF16[i] {
			t.Fatalf("f16 idx=%d got=%v want=%v", i, got[i], wantF16[i])
		}
	}

	// BFloat16 mempertahankan range float32 tetapi presisi mantissa lebih rendah.
	srcBF, err := From([]float32{0, 1, -2.5, 1024}, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer srcBF.Close()
	bf, err := Cast(srcBF, dtype.BFloat16)
	if err != nil {
		t.Fatal(err)
	}
	defer bf.Close()
	backBF, err := Cast(bf, dtype.Float32)
	if err != nil {
		t.Fatal(err)
	}
	defer backBF.Close()
	gotBF, err := Read[float32](backBF)
	if err != nil {
		t.Fatal(err)
	}
	wantBF := []float32{0, 1, -2.5, 1024}
	for i := range wantBF {
		if gotBF[i] != wantBF[i] {
			t.Fatalf("bf16 idx=%d got=%v want=%v", i, gotBF[i], wantBF[i])
		}
	}
}

func TestCastBoolAndUnsigned(t *testing.T) {
	src, err := From([]int32{-1, 0, 2}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	b, err := Cast(src, dtype.Bool)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	gotB, err := Read[bool](b)
	if err != nil {
		t.Fatal(err)
	}
	wantB := []bool{true, false, true}
	for i := range wantB {
		if gotB[i] != wantB[i] {
			t.Fatalf("bool got=%v want=%v", gotB, wantB)
		}
	}

	u, err := Cast(src, dtype.Uint8)
	if err != nil {
		t.Fatal(err)
	}
	defer u.Close()
	gotU, err := Read[uint8](u)
	if err != nil {
		t.Fatal(err)
	}
	wantU := []uint8{0, 0, 2}
	for i := range wantU {
		if gotU[i] != wantU[i] {
			t.Fatalf("uint8 got=%v want=%v", gotU, wantU)
		}
	}
}

func TestCastUnsupportedAndInvalid(t *testing.T) {
	src, err := From([]complex64{complex(1, 2)}, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	if _, err := Cast(src, dtype.Float32); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("cast from complex err=%v", err)
	}
	f, err := From([]float32{1}, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if _, err := Cast(f, dtype.Complex64); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("cast to complex err=%v", err)
	}
	if _, err := Cast(nil, dtype.Float32); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil src err=%v", err)
	}
	if _, err := Cast(f, dtype.Invalid); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("invalid target err=%v", err)
	}
}

func TestCastPreservesShape(t *testing.T) {
	src, err := From([]int16{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	out, err := Cast(src, dtype.Int32)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	meta, err := out.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	dims := meta.Shape().Dims()
	if len(dims) != 2 || dims[0] != 2 || dims[1] != 3 {
		t.Fatalf("dims=%v", dims)
	}
}

func TestCastGoldenEdgeCases(t *testing.T) {
	src, err := From([]float64{
		math.NaN(), math.Inf(1), math.Inf(-1), 0, math.Copysign(0, -1),
		math.Nextafter(0, 1), math.MaxFloat64,
	}, 7)
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()

	f32, err := Cast(src, dtype.Float32)
	if err != nil {
		t.Fatal(err)
	}
	defer f32.Close()
	gotF32, err := Read[float32](f32)
	if err != nil {
		t.Fatal(err)
	}
	if !math.IsNaN(float64(gotF32[0])) || !math.IsInf(float64(gotF32[1]), 1) || !math.IsInf(float64(gotF32[2]), -1) {
		t.Fatalf("f32 special got=%v", gotF32[:3])
	}
	if gotF32[3] != 0 || math.Signbit(float64(gotF32[3])) {
		t.Fatalf("f32 +0 got=%v", gotF32[3])
	}
	if gotF32[4] != 0 {
		t.Fatalf("f32 -0 value got=%v", gotF32[4])
	}

	f16, err := Cast(src, dtype.Float16)
	if err != nil {
		t.Fatal(err)
	}
	defer f16.Close()
	back16, err := Cast(f16, dtype.Float32)
	if err != nil {
		t.Fatal(err)
	}
	defer back16.Close()
	got16, err := Read[float32](back16)
	if err != nil {
		t.Fatal(err)
	}
	if !math.IsNaN(float64(got16[0])) || !math.IsInf(float64(got16[1]), 1) || !math.IsInf(float64(got16[2]), -1) {
		t.Fatalf("f16 special got=%v", got16[:3])
	}

	toI16, err := Cast(src, dtype.Int16)
	if err != nil {
		t.Fatal(err)
	}
	defer toI16.Close()
	gotI16, err := Read[int16](toI16)
	if err != nil {
		t.Fatal(err)
	}
	wantI16 := []int16{0, math.MaxInt16, math.MinInt16, 0, 0, 0, math.MaxInt16}
	for i := range wantI16 {
		if gotI16[i] != wantI16[i] {
			t.Fatalf("i16 idx=%d got=%v want=%v all=%v", i, gotI16[i], wantI16[i], gotI16)
		}
	}
}
