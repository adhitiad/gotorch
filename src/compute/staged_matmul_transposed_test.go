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

	registry, err := NewDefaultCPURegistry()
	if err != nil {
		t.Fatal(err)
	}
	defer registry.Close()
	spec := KernelSpec{Operation: op, DType: dt, Layout: tensor.LayoutContiguous}
	call := Invocation{
		Inputs:  []Argument{argOfBughunt(t, aTensor), argOfBughunt(t, wtTensor)},
		Outputs: []Argument{argOfBughunt(t, outTensor)},
	}
	if err := registry.Execute(context.Background(), spec, call); err != nil {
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
