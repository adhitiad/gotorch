package compute

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Regresi numerik A3: reduksi dan matmul float32 pada backend SIMD
// mengakumulasi dalam float32 (lane parsial / akumulator float32),
// sedangkan referensi Pure Go mengakumulasi dalam float64 lalu
// membulatkan sekali. Pada data adversarial dengan pembatalan
// ekstrem, akumulasi float32 overflow ke Inf/NaN sementara hasil
// float64 finite dan kecil. Backend SIMD harus mengakumulasi
// float32 dalam float64 (pelebaran), bukan float32.
func TestSIMDFloat32ReductionMatMulWideAccumulation(t *testing.T) {
	backend := NewSIMDCPUBackend()
	if backend == nil {
		t.Skip("SIMD experiment disabled or CPU feature unavailable")
	}
	ref := NewReferenceCPUBackend()

	// --- Sum/Mean float32: pola [1e38, 1, -1e38, 1] berulang. ---
	// Referensi float64 sekuensial finite; lane float32 SIMD lama
	// menjumlahkan 1e38 pada lane yang sama hingga overflow.
	const n = 64
	vals := make([]float64, n)
	for i := range vals {
		switch i % 4 {
		case 0:
			vals[i] = 1e38
		case 1:
			vals[i] = 1
		case 2:
			vals[i] = -1e38
		default:
			vals[i] = 1
		}
	}
	for _, op := range []string{OpSum, OpMean} {
		spec := KernelSpec{Operation: op, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
		gotArg := typedFloatScalarOutput(t, dtype.Float32)
		wantArg := typedFloatScalarOutput(t, dtype.Float32)
		inGot := typedFloatArg(t, dtype.Float32, vals)
		inWant := typedFloatArg(t, dtype.Float32, vals)
		if err := Run(context.Background(), backend, spec, Invocation{
			Inputs: []Argument{inGot}, Outputs: []Argument{gotArg},
		}); err != nil {
			t.Fatalf("simd %s: %v", op, err)
		}
		if err := Run(context.Background(), ref, spec, Invocation{
			Inputs: []Argument{inWant}, Outputs: []Argument{wantArg},
		}); err != nil {
			t.Fatalf("ref %s: %v", op, err)
		}
		got, err := readFloat(gotArg, 0, dtype.Float32)
		if err != nil {
			t.Fatal(err)
		}
		want, err := readFloat(wantArg, 0, dtype.Float32)
		if err != nil {
			t.Fatal(err)
		}
		if math.IsNaN(got) || math.IsInf(got, 0) {
			t.Fatalf("simd %s adversarial = %v, want finite (referensi %v)", op, got, want)
		}
		// Pembatalan katastrofik: reassosiasi lane float64 berbeda
		// dari urutan sekuensial referensi pada selisih absolut
		// kecil terhadap skala suku (kedua finite). Yang dipin di
		// sini adalah kelas presisi akumulasi: hasil harus tetap
		// kecil (jumlah sejati 32 untuk pola ini), bukan Inf/NaN
		// dari parsial float32 lama.
		bound := 2.0
		if op == OpSum {
			bound = 2 * float64(n)
		}
		if math.Abs(got) > bound {
			t.Fatalf("simd %s adversarial = %v, want |got| <= %v (referensi %v)", op, got, bound, want)
		}
	}

	// --- MatMul float32: baris [2e38, 2e38, -2e38, -2e38, 1, 0,0,0]
	// dikali matriks semua-satu. Referensi float64: 1 per keluaran.
	// Akumulator float32: 2e38+2e38 overflow ke Inf.
	const mm, kk, nn = 8, 8, 8
	aVals := make([]float64, mm*kk)
	rowPattern := []float64{2e38, 2e38, -2e38, -2e38, 1, 0, 0, 0}
	for r := 0; r < mm; r++ {
		copy(aVals[r*kk:(r+1)*kk], rowPattern)
	}
	bVals := make([]float64, kk*nn)
	for i := range bVals {
		bVals[i] = 1
	}
	mmSpec := KernelSpec{Operation: OpMatMul, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	aGot := typedFloatArg2DVals(t, dtype.Float32, mm, kk, aVals)
	bGot := typedFloatArg2DVals(t, dtype.Float32, kk, nn, bVals)
	gotOut := typedFloatOutput2D(t, dtype.Float32, mm, nn)
	aWant := typedFloatArg2DVals(t, dtype.Float32, mm, kk, aVals)
	bWant := typedFloatArg2DVals(t, dtype.Float32, kk, nn, bVals)
	wantOut := typedFloatOutput2D(t, dtype.Float32, mm, nn)
	if err := Run(context.Background(), backend, mmSpec, Invocation{
		Inputs: []Argument{aGot, bGot}, Outputs: []Argument{gotOut},
	}); err != nil {
		t.Fatalf("simd matmul: %v", err)
	}
	if err := Run(context.Background(), ref, mmSpec, Invocation{
		Inputs: []Argument{aWant, bWant}, Outputs: []Argument{wantOut},
	}); err != nil {
		t.Fatalf("ref matmul: %v", err)
	}
	for i := int64(0); i < mm*nn; i++ {
		got, err := readFloat(gotOut, i, dtype.Float32)
		if err != nil {
			t.Fatal(err)
		}
		want, err := readFloat(wantOut, i, dtype.Float32)
		if err != nil {
			t.Fatal(err)
		}
		if math.IsNaN(got) || math.IsInf(got, 0) {
			t.Fatalf("simd matmul[%d] adversarial = %v, want finite %v", i, got, want)
		}
		if diff := math.Abs(got - want); diff > 1e-3+1e-3*math.Abs(want) {
			t.Fatalf("simd matmul[%d] adversarial = %v, want %v", i, got, want)
		}
	}
}
