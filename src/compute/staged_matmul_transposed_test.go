package compute

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// nilaiDeterministikT48 menghasilkan nilai pseudo-random deterministik
// dalam rentang (-2, 2) untuk pengujian kernel tertranspos T48.4.
func nilaiDeterministikT48(seed uint64, count int) []float64 {
	out := make([]float64, count)
	state := seed
	for i := range out {
		state = state*6364136223846793005 + 1442695040888963407
		out[i] = float64(int64(state>>33)%4000)/1000.0 - 2.0
	}
	return out
}

func expectedMatMulTransposed(a []float64, w []float64, m, k, n int, relu bool) []float64 {
	out := make([]float64, m*n)
	for r := 0; r < m; r++ {
		for j := 0; j < n; j++ {
			acc := float64(0)
			for kk := 0; kk < k; kk++ {
				acc += a[r*k+kk] * w[j*k+kk]
			}
			if relu && acc < 0 {
				acc = 0
			}
			out[r*n+j] = acc
		}
	}
	return out
}

func runTransposedMatMulT48(t *testing.T, dt dtype.DType, op string, m, k, n int) []float64 {
	t.Helper()
	count := m * k
	aVals := nilaiDeterministikT48(0xA17C48, count)
	wVals := nilaiDeterministikT48(0xB0B48, n*k)
	var aTensor, wTensor, wtTensor, outTensor *tensor.Tensor
	var err error
	switch dt {
	case dtype.Float32:
		a64 := make([]float32, count)
		for i, v := range aVals {
			a64[i] = float32(v)
		}
		w64 := make([]float32, n*k)
		for i, v := range wVals {
			w64[i] = float32(v)
		}
		// Nilai efektif float32 yang dibaca kernel dan referensi
		// harus nilai hasil pembulatan yang sama.
		for i := range aVals {
			aVals[i] = float64(a64[i])
		}
		for i := range wVals {
			wVals[i] = float64(w64[i])
		}
		aTensor, err = tensor.From(a64, int64(m), int64(k))
		if err != nil {
			t.Fatal(err)
		}
		wTensor, err = tensor.From(w64, int64(n), int64(k))
		if err != nil {
			t.Fatal(err)
		}
		outTensor, err = tensor.NewTensor(dtype.Float32, int64(m), int64(n))
		if err != nil {
			t.Fatal(err)
		}
	case dtype.Float64:
		aTensor, err = tensor.From(aVals, int64(m), int64(k))
		if err != nil {
			t.Fatal(err)
		}
		wTensor, err = tensor.From(wVals, int64(n), int64(k))
		if err != nil {
			t.Fatal(err)
		}
		outTensor, err = tensor.NewTensor(dtype.Float64, int64(m), int64(n))
		if err != nil {
			t.Fatal(err)
		}
	default:
		t.Fatalf("dtype %s tidak didukung uji ini", dt)
	}
	defer aTensor.Close()
	defer wTensor.Close()
	defer outTensor.Close()
	wtTensor, err = wTensor.Transpose()
	if err != nil {
		t.Fatal(err)
	}
	defer wtTensor.Close()
	wtMeta, err := wtTensor.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if wtMeta.Layout() == tensor.LayoutContiguous && !(k == 1 || n == 1) {
		t.Fatalf("view transpos berlayout contiguous tak terduga untuk bentuk %dx%d", k, n)
	}

	// Bit-identity diklaim terhadap kernel referensi scalar; jalankan
	// backend referensi langsung agar registry (yang pada build SIMD
	// amd64 dapat memilih kernel dot-product parsial) tidak mengubah
	// urutan jumlah. Jalur registry diuji terpisah berbasis toleransi
	// pada TestTransposedBMatMulRegistryPathT48.
	spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
	call := Invocation{
		Inputs:  []Argument{argOfBughunt(t, aTensor), argOfBughunt(t, wtTensor)},
		Outputs: []Argument{argOfBughunt(t, outTensor)},
	}
	if err := Run(context.Background(), NewReferenceCPUBackend(), spec, call); err != nil {
		t.Fatalf("matmul B tertranspos m=%d k=%d n=%d dtype=%s op=%s: %v", m, k, n, dt, op, err)
	}

	relu := op == OpFusedMatMulRelu
	want := expectedMatMulTransposed(aVals, wVals, m, k, n, relu)
	var got []float64
	switch dt {
	case dtype.Float32:
		got32, err := tensor.Read[float32](outTensor)
		if err != nil {
			t.Fatal(err)
		}
		got = make([]float64, len(got32))
		for i, v := range got32 {
			got[i] = float64(v)
			// Akumulasi float64 menaik yang identik harus
			// menghasilkan pembulatan float32 yang sama persis.
			if math.Float32bits(v) != math.Float32bits(float32(want[i])) {
				t.Fatalf("index %d: got %v (bits %08x), want %v (bits %08x)", i, v, math.Float32bits(v), want[i], math.Float32bits(float32(want[i])))
			}
		}
	case dtype.Float64:
		got, err = tensor.Read[float64](outTensor)
		if err != nil {
			t.Fatal(err)
		}
		for i := range got {
			if math.Float64bits(got[i]) != math.Float64bits(want[i]) {
				t.Fatalf("index %d: got %v, want %v", i, got[i], want[i])
			}
		}
	}
	return got
}

// TestTransposedBMatMulBitIdentical membuktikan kernel typed T48.4
// bit-identical dengan akumulasi float64 menaik referensi untuk
// float32/float64 pada beragam bentuk termasuk ekor ganjil dan
// dimensi satu.
func TestTransposedBMatMulBitIdentical(t *testing.T) {
	shapes := [][3]int{
		{1, 1, 7},
		{1, 33, 17},
		{3, 5, 4},
		{2, 64, 48},
		{5, 1, 3},
		{4, 7, 1},
		{1, 576, 64},
	}
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, s := range shapes {
			runTransposedMatMulT48(t, dt, OpMatMul, s[0], s[1], s[2])
		}
	}
}

// runMatMulBiasT48 menjalankan matmul tiga input (dengan bias) dalam
// tiga bentuk B dan memverifikasi hasil bit-identical terhadap
// akumulasi float64 menaik plus bias sebelum pembulatan akhir.
func runMatMulBiasT48(t *testing.T, dt dtype.DType, mode string, m, k, n int, useRegistry bool) {
	t.Helper()
	aVals := nilaiDeterministikT48(0xA17C48, m*k)
	wVals := nilaiDeterministikT48(0xB0B48, n*k) // underlying [n,k] untuk mode transposed
	biasVals := nilaiDeterministikT48(0xB1A5, n)

	var aTensor, bTensor, biasTensor, outTensor *tensor.Tensor
	var err error
	materialize := func(vals []float64, dims ...int64) *tensor.Tensor {
		var out *tensor.Tensor
		switch dt {
		case dtype.Float32:
			converted := make([]float32, len(vals))
			for i, v := range vals {
				converted[i] = float32(v)
			}
			out, err = tensor.From(converted, dims...)
		case dtype.Float64:
			out, err = tensor.From(vals, dims...)
		}
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	// Nilai efektif sesudah pembulatan dtype yang sama untuk referensi.
	effective := func(vals []float64) []float64 {
		if dt != dtype.Float32 {
			return vals
		}
		out := make([]float64, len(vals))
		for i, v := range vals {
			out[i] = float64(float32(v))
		}
		return out
	}
	aTensor = materialize(aVals, int64(m), int64(k))
	defer aTensor.Close()
	biasTensor = materialize(biasVals, int64(n))
	defer biasTensor.Close()
	outTensor, err = tensor.NewTensor(dt, int64(m), int64(n))
	if err != nil {
		t.Fatal(err)
	}
	defer outTensor.Close()

	aEff := effective(aVals)
	biasEff := effective(biasVals)
	var bLogical []float64 // nilai B[k][j] efektif, row-major [k,n]
	switch mode {
	case "transposed":
		wTensor := materialize(wVals, int64(n), int64(k))
		defer wTensor.Close()
		bTensor, err = wTensor.Transpose()
		if err != nil {
			t.Fatal(err)
		}
		defer bTensor.Close()
		wEff := effective(wVals)
		bLogical = make([]float64, k*n)
		for kk := 0; kk < k; kk++ {
			for j := 0; j < n; j++ {
				bLogical[kk*n+j] = wEff[j*k+kk]
			}
		}
	case "contiguous":
		// B logis [k,n] dibangun langsung; nilai underlying [n,k]
		// tidak dipakai pada mode ini.
		bVals := nilaiDeterministikT48(0xB0B48, k*n)
		bTensor = materialize(bVals, int64(k), int64(n))
		defer bTensor.Close()
		bLogical = effective(bVals)
	case "generic-strided":
		// B [k,n] sebagai irisan kolom dari backing [k,2n] dengan
		// stride baris 2n: bukan pola transpos maupun contiguous.
		backing := make([]float64, k*2*n)
		bLogical = make([]float64, k*n)
		src := nilaiDeterministikT48(0xB0B48, k*n)
		srcEff := effective(src)
		for kk := 0; kk < k; kk++ {
			for j := 0; j < n; j++ {
				backing[kk*2*n+j] = src[kk*n+j]
				bLogical[kk*n+j] = srcEff[kk*n+j]
			}
		}
		backingTensor := materialize(backing, int64(k), int64(2*n))
		defer backingTensor.Close()
		bTensor, err = backingTensor.Slice(1, 0, int64(n), 1)
		if err != nil {
			t.Fatal(err)
		}
		defer bTensor.Close()
	default:
		t.Fatalf("mode tak dikenal %q", mode)
	}

	spec := KernelSpec{Operation: OpMatMul, DType: dt, Layout: tensor.LayoutContiguous}
	call := Invocation{
		Inputs:  []Argument{argOfBughunt(t, aTensor), argOfBughunt(t, bTensor), argOfBughunt(t, biasTensor)},
		Outputs: []Argument{argOfBughunt(t, outTensor)},
	}
	if useRegistry {
		registry, err := NewDefaultCPURegistry()
		if err != nil {
			t.Fatal(err)
		}
		defer registry.Close()
		if err := registry.Execute(context.Background(), spec, call); err != nil {
			t.Fatalf("registry mode %s dtype %s m=%d k=%d n=%d: %v", mode, dt, m, k, n, err)
		}
	} else if err := Run(context.Background(), NewReferenceCPUBackend(), spec, call); err != nil {
		t.Fatalf("mode %s dtype %s m=%d k=%d n=%d: %v", mode, dt, m, k, n, err)
	}
	var got []float64
	switch dt {
	case dtype.Float32:
		got32, err := tensor.Read[float32](outTensor)
		if err != nil {
			t.Fatal(err)
		}
		got = make([]float64, len(got32))
		for i, v := range got32 {
			got[i] = float64(v)
		}
	case dtype.Float64:
		got, err = tensor.Read[float64](outTensor)
		if err != nil {
			t.Fatal(err)
		}
	}
	for r := 0; r < m; r++ {
		for j := 0; j < n; j++ {
			acc := float64(0)
			for kk := 0; kk < k; kk++ {
				acc += aEff[r*k+kk] * bLogical[kk*n+j]
			}
			acc += biasEff[j]
			want := acc
			if dt == dtype.Float32 {
				want = float64(float32(acc))
			}
			idx := r*n + j
			if useRegistry {
				// Jalur registry dapat memilih kernel SIMD
				// dot-product (amd64+GOEXPERIMENT=simd) dengan
				// urutan jumlah parsial berbeda; kualitas diukur
				// terhadap toleransi matmul resmi, bukan bit.
				tol, ok := DefaultTolerance(OpMatMul, dt)
				if !ok {
					t.Fatal("toleransi matmul tidak ditemukan")
				}
				if !tol.Close(got[idx], want) {
					t.Fatalf("registry mode %s dtype %s index %d: got %v, want %v dalam toleransi %v", mode, dt, idx, got[idx], want, tol)
				}
				continue
			}
			if math.Float64bits(got[idx]) != math.Float64bits(want) {
				t.Fatalf("mode %s dtype %s index %d: got %v, want bit-identical %v", mode, dt, idx, got[idx], want)
			}
		}
	}
}

// TestMatMulBiasBitIdenticalT48 membuktikan epilog bias terfusi
// bit-identical pada ketiga jalur (transposed typed, contiguous
// typed, generik strided) — kualitas output tidak menurun dari
// jalur lama yang menambahkannya sebelum pembulatan.
func TestMatMulBiasBitIdenticalT48(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, mode := range []string{"transposed", "contiguous", "generic-strided"} {
			runMatMulBiasT48(t, dt, mode, 2, 5, 4, false)
			runMatMulBiasT48(t, dt, mode, 1, 33, 17, false)
		}
	}
}

// TestMatMulBiasRegistryPathT48 membuktikan jalur registry dispatch
// (yang pada build SIMD amd64 memilih kernel dot-product SIMD untuk
// pola transposed) menghasilkan nilai dalam toleransi resmi matmul
// terhadap referensi float64 — kualitas terukur, bukan bit claim.
func TestMatMulBiasRegistryPathT48(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, mode := range []string{"transposed", "contiguous", "generic-strided"} {
			runMatMulBiasT48(t, dt, mode, 2, 5, 4, true)
			runMatMulBiasT48(t, dt, mode, 1, 576, 64, true)
		}
	}
}

// polaNilaiT48 adalah pola nilai deterministik bersama Go/Python
// untuk pengukuran akurasi: v(i) = ((((i*2654435761) mod 2^32) >> 8)
// mod 2000 - 1000) / 500, dalam float32.
func polaNilaiT48(i int) float32 {
	u := (uint64(i) * 2654435761) & 0xFFFFFFFF
	return float32(int64((u>>8)%2000)-1000) / 500.0
}

// TestTransposedAccuracyVsSequentialT48 melaporkan (log) galat maksimum
// jalur registry terhadap akumulasi float64 sekuensial untuk pola
// bersama Go/Python. Nilai ini dibandingkan dengan galat SGEMM
// PyTorch pada data identik sebagai syarat kualitas.
func TestTransposedAccuracyVsSequentialT48(t *testing.T) {
	const m, k, n = 2, 576, 1024
	aVals := make([]float32, m*k)
	wVals := make([]float32, n*k)
	for i := range aVals {
		aVals[i] = polaNilaiT48(i)
	}
	for i := range wVals {
		wVals[i] = polaNilaiT48(1000003 + i)
	}
	aTensor, err := tensor.From(aVals, m, k)
	if err != nil {
		t.Fatal(err)
	}
	defer aTensor.Close()
	wTensor, err := tensor.From(wVals, n, k)
	if err != nil {
		t.Fatal(err)
	}
	defer wTensor.Close()
	wtTensor, err := wTensor.Transpose()
	if err != nil {
		t.Fatal(err)
	}
	defer wtTensor.Close()
	outTensor, err := tensor.NewTensor(dtype.Float32, m, n)
	if err != nil {
		t.Fatal(err)
	}
	defer outTensor.Close()

	registry, err := NewDefaultCPURegistry()
	if err != nil {
		t.Fatal(err)
	}
	defer registry.Close()
	spec := KernelSpec{Operation: OpMatMul, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	call := Invocation{
		Inputs:  []Argument{argOfBughunt(t, aTensor), argOfBughunt(t, wtTensor)},
		Outputs: []Argument{argOfBughunt(t, outTensor)},
	}
	if err := registry.Execute(context.Background(), spec, call); err != nil {
		t.Fatal(err)
	}
	got, err := tensor.Read[float32](outTensor)
	if err != nil {
		t.Fatal(err)
	}
	maxAbs, maxRel := float64(0), float64(0)
	for r := 0; r < m; r++ {
		for j := 0; j < n; j++ {
			acc := float64(0)
			for kk := 0; kk < k; kk++ {
				acc += float64(aVals[r*k+kk]) * float64(wVals[j*k+kk])
			}
			want := float32(acc)
			diff := math.Abs(float64(got[r*n+j]) - float64(want))
			scale := math.Max(1, math.Abs(float64(want)))
			if diff > maxAbs {
				maxAbs = diff
			}
			if diff/scale > maxRel {
				maxRel = diff / scale
			}
		}
	}
	decision, _ := registry.Explain(spec, call)
	t.Logf("T48ACCURACY selected=%s max_abs_err=%g max_rel_err=%g first_a=%v first_w=%v", decision.Selected, maxAbs, maxRel, aVals[0], wVals[0])
}

func TestTransposedBMatMulRelu(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		runTransposedMatMulT48(t, dt, OpFusedMatMulRelu, 3, 11, 9)
	}
}

// TestTransposedBMatMulCancelledContext memastikan konteks yang sudah
// dibatalkan menolak eksekusi tanpa menulis output.
func TestTransposedBMatMulCancelledContext(t *testing.T) {
	aTensor, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer aTensor.Close()
	wTensor, err := tensor.From([]float32{1, 0, 0, 1}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer wTensor.Close()
	wtTensor, err := wTensor.Transpose()
	if err != nil {
		t.Fatal(err)
	}
	defer wtTensor.Close()
	outTensor, err := tensor.NewTensor(dtype.Float32, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer outTensor.Close()

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	registry, err := NewDefaultCPURegistry()
	if err != nil {
		t.Fatal(err)
	}
	defer registry.Close()
	err = registry.Execute(ctx, KernelSpec{Operation: OpMatMul, DType: dtype.Float32, Layout: tensor.LayoutContiguous}, Invocation{
		Inputs:  []Argument{argOfBughunt(t, aTensor), argOfBughunt(t, wtTensor)},
		Outputs: []Argument{argOfBughunt(t, outTensor)},
	})
	if err == nil {
		t.Fatal("matmul dengan konteks dibatalkan berhasil, want error")
	}
	got, err := tensor.Read[float32](outTensor)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range got {
		if v != 0 {
			t.Fatalf("output[%d] = %v setelah pembatalan, want 0", i, v)
		}
	}
}

// TestTransposedBMatMulAliasedOutputFallback memastikan output yang
// beralias dengan input tidak ditulis langsung oleh kernel typed;
// jalur fallback menolaknya seperti perilaku generik yang ada.
func TestTransposedBMatMulAliasedOutputFallback(t *testing.T) {
	aTensor, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer aTensor.Close()
	wTensor, err := tensor.From([]float32{1, 0, 0, 1}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer wTensor.Close()
	wtTensor, err := wTensor.Transpose()
	if err != nil {
		t.Fatal(err)
	}
	defer wtTensor.Close()

	registry, err := NewDefaultCPURegistry()
	if err != nil {
		t.Fatal(err)
	}
	defer registry.Close()
	// Output memakai storage A yang sama dengan metadata [2,2]:
	// kernel typed wajib menolak jalur langsungnya.
	err = registry.Execute(context.Background(), KernelSpec{Operation: OpMatMul, DType: dtype.Float32, Layout: tensor.LayoutContiguous}, Invocation{
		Inputs:  []Argument{argOfBughunt(t, aTensor), argOfBughunt(t, wtTensor)},
		Outputs: []Argument{argOfBughunt(t, aTensor)},
	})
	if err == nil {
		t.Fatal("matmul output beralias berhasil, want penolakan fallback")
	}
	got, err := tensor.Read[float32](aTensor)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{1, 2, 3, 4}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("input berubah pada index %d: got %v, want %v", i, got[i], want[i])
		}
	}
}
