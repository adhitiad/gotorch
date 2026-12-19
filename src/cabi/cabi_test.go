package cabi

import (
	"math"
	"strings"
	"sync"
	"testing"
)

const cabiTol = 1e-5

func approxEq(got, want float32) bool {
	diff := math.Abs(float64(got - want))
	scale := math.Max(math.Abs(float64(want)), 1.0)
	return diff <= cabiTol*scale
}

func approxEq64(got, want float64) bool {
	diff := math.Abs(got - want)
	scale := math.Max(math.Abs(want), 1.0)
	return diff <= cabiTol*scale
}

func newTestTensor(t *testing.T, vals []float32, dims ...int32) uint64 {
	t.Helper()
	h, code := TensorFromF32(vals, dims)
	if code != CodeOK {
		t.Fatalf("TensorFromF32: code %d", code)
	}
	return h
}

func newTestTensorF64(t *testing.T, vals []float64, dims ...int32) uint64 {
	t.Helper()
	h, code := TensorFromF64(vals, dims)
	if code != CodeOK {
		t.Fatalf("TensorFromF64: code %d", code)
	}
	return h
}

func readHandle(t *testing.T, h uint64) []float32 {
	t.Helper()
	n, code := TensorSize(h)
	if code != CodeOK {
		t.Fatalf("TensorSize: code %d", code)
	}
	out := make([]float32, n)
	if code := TensorToF32(h, out); code != CodeOK {
		t.Fatalf("TensorToF32: code %d", code)
	}
	return out
}

func TestTensorLifecycle(t *testing.T) {
	h := newTestTensor(t, []float32{1, 2, 3, 4}, 2, 2)
	if n, code := TensorSize(h); code != CodeOK || n != 4 {
		t.Fatalf("size = %d (code %d), want 4", n, code)
	}
	if rank, code := TensorNDim(h); code != CodeOK || rank != 2 {
		t.Fatalf("ndim = %d (code %d), want 2", rank, code)
	}
	shape := make([]int32, 2)
	if w, code := TensorShape(h, shape); code != CodeOK || w != 2 || shape[0] != 2 || shape[1] != 2 {
		t.Fatalf("shape = %v (written %d, code %d), want [2 2]", shape, w, code)
	}
	vals := readHandle(t, h)
	if len(vals) != 4 || vals[0] != 1 || vals[3] != 4 {
		t.Fatalf("round-trip = %v, want [1 2 3 4]", vals)
	}
	if code := TensorFree(h); code != CodeOK {
		t.Fatalf("free: code %d", code)
	}
	if code := TensorFree(h); code != CodeInvalidHandle {
		t.Fatalf("double free: code %d, want %d", code, CodeInvalidHandle)
	}
	if _, code := TensorSize(h); code != CodeInvalidHandle {
		t.Fatalf("use-after-free size: code %d, want %d", code, CodeInvalidHandle)
	}
}

func TestFloat64Lifecycle(t *testing.T) {
	h := newTestTensorF64(t, []float64{1.5, 2.5, 3.5, 4.5}, 4)
	defer TensorFree(h)
	vals := make([]float64, 4)
	if code := TensorToF64(h, vals); code != CodeOK {
		t.Fatalf("TensorToF64: code %d", code)
	}
	for i, want := range []float64{1.5, 2.5, 3.5, 4.5} {
		if vals[i] != want {
			t.Fatalf("round-trip[%d] = %v, want %v", i, vals[i], want)
		}
	}
	// f32 reader pada tensor f64 harus mismatch dtype, bukan crash.
	if code := TensorToF32(h, make([]float32, 4)); code != CodeDTypeMismatch {
		t.Fatalf("TensorToF32 pada f64: code %d, want %d", code, CodeDTypeMismatch)
	}
}

func TestElementwiseOpsDifferential(t *testing.T) {
	xs := []float32{-2, -0.5, 0.5, 2}
	ys := []float32{1, 2, 0.5, -1}
	xh := newTestTensor(t, xs, 4)
	yh := newTestTensor(t, ys, 4)
	defer func() {
		TensorFree(xh)
		TensorFree(yh)
	}()

	cases := []struct {
		name string
		run  func() (uint64, int32)
		want func(i int) float64
	}{
		{"add", func() (uint64, int32) { return AddF32(xh, yh) }, func(i int) float64 { return float64(xs[i]) + float64(ys[i]) }},
		{"sub", func() (uint64, int32) { return SubF32(xh, yh) }, func(i int) float64 { return float64(xs[i]) - float64(ys[i]) }},
		{"mul", func() (uint64, int32) { return MulF32(xh, yh) }, func(i int) float64 { return float64(xs[i]) * float64(ys[i]) }},
		{"div", func() (uint64, int32) { return DivF32(xh, yh) }, func(i int) float64 { return float64(xs[i]) / float64(ys[i]) }},
		{"relu", func() (uint64, int32) { return ReluF32(xh) }, func(i int) float64 { return math.Max(0, float64(xs[i])) }},
		{"sigmoid", func() (uint64, int32) { return SigmoidF32(xh) }, func(i int) float64 { return 1.0 / (1.0 + math.Exp(float64(-xs[i]))) }},
		{"tanh", func() (uint64, int32) { return TanhF32(xh) }, func(i int) float64 { return math.Tanh(float64(xs[i])) }},
	}
	for _, tc := range cases {
		h, code := tc.run()
		if code != CodeOK || h == 0 {
			t.Fatalf("%s: code %d handle %d", tc.name, code, h)
		}
		got := readHandle(t, h)
		for i := range got {
			want := float32(tc.want(i))
			if !approxEq(got[i], want) {
				t.Fatalf("%s[%d] = %v, want %v", tc.name, i, got[i], want)
			}
		}
		TensorFree(h)
	}
}

func TestFloat64OpsDifferential(t *testing.T) {
	xs := []float64{-2.5, -0.5, 0.5, 2.5}
	ys := []float64{1.5, 2, 0.5, -1}
	xh := newTestTensorF64(t, xs, 4)
	yh := newTestTensorF64(t, ys, 4)
	defer func() {
		TensorFree(xh)
		TensorFree(yh)
	}()
	cases := []struct {
		name string
		run  func() (uint64, int32)
		want func(i int) float64
	}{
		{"add", func() (uint64, int32) { return AddF64(xh, yh) }, func(i int) float64 { return xs[i] + ys[i] }},
		{"mul", func() (uint64, int32) { return MulF64(xh, yh) }, func(i int) float64 { return xs[i] * ys[i] }},
		{"relu", func() (uint64, int32) { return ReluF64(xh) }, func(i int) float64 { return math.Max(0, xs[i]) }},
		{"sigmoid", func() (uint64, int32) { return SigmoidF64(xh) }, func(i int) float64 { return 1.0 / (1.0 + math.Exp(-xs[i])) }},
		{"tanh", func() (uint64, int32) { return TanhF64(xh) }, func(i int) float64 { return math.Tanh(xs[i]) }},
	}
	for _, tc := range cases {
		h, code := tc.run()
		if code != CodeOK || h == 0 {
			t.Fatalf("%s: code %d handle %d", tc.name, code, h)
		}
		n, code := TensorSize(h)
		if code != CodeOK || n != 4 {
			t.Fatalf("%s: size %d code %d", tc.name, n, code)
		}
		got := make([]float64, n)
		if code := TensorToF64(h, got); code != CodeOK {
			t.Fatalf("%s: to_f64 code %d", tc.name, code)
		}
		for i := range got {
			if !approxEq64(got[i], tc.want(i)) {
				t.Fatalf("%s[%d] = %v, want %v", tc.name, i, got[i], tc.want(i))
			}
		}
		TensorFree(h)
	}
}

func TestBroadcastingDifferential(t *testing.T) {
	// [2,4] + [4] (row broadcast) dan [4] + [1] (skalar broadcast).
	xs := []float32{1, 2, 3, 4, 10, 20, 30, 40}
	row := []float32{0.5, 1, 1.5, 2}
	scalar := []float32{3}
	xh := newTestTensor(t, xs, 2, 4)
	rh := newTestTensor(t, row, 4)
	sh := newTestTensor(t, scalar, 1)
	defer func() {
		TensorFree(xh)
		TensorFree(rh)
		TensorFree(sh)
	}()

	h, code := AddF32(xh, rh)
	if code != CodeOK || h == 0 {
		t.Fatalf("add [2,4]+[4]: code %d", code)
	}
	if rank, _ := TensorNDim(h); rank != 2 {
		t.Fatalf("broadcast output rank = %d, want 2", rank)
	}
	got := readHandle(t, h)
	want := []float32{1.5, 3, 4.5, 6, 10.5, 21, 31.5, 42}
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("broadcast add[%d] = %v, want %v", i, got[i], want[i])
		}
	}
	TensorFree(h)

	h, code = MulF32(xh, sh)
	if code != CodeOK || h == 0 {
		t.Fatalf("mul [2,4]+[1]: code %d", code)
	}
	got = readHandle(t, h)
	wantMul := []float32{3, 6, 9, 12, 30, 60, 90, 120}
	for i := range got {
		if got[i] != wantMul[i] {
			t.Fatalf("broadcast mul[%d] = %v, want %v", i, got[i], wantMul[i])
		}
	}
	TensorFree(h)

	// Shape yang tidak dapat di-broadcast tetap ditolak.
	bh := newTestTensor(t, []float32{1, 2, 3}, 3)
	defer TensorFree(bh)
	if _, code := AddF32(xh, bh); code != CodeShapeMismatch {
		t.Fatalf("add [2,4]+[3]: code %d, want %d", code, CodeShapeMismatch)
	}
}

// TestDerivedOutputSizeLimit meregangkan batas elemen untuk shape TURUNAN
// (broadcast dan matmul) yang tidak melewati validateShape input C langsung:
// output > MaxTensorElements harus ditolak CodeSizeLimit SEBELUM alokasi
// (bug-hunt 2026-12-20, BUG-1 / ADR-0025 keputusan 7).
func TestDerivedOutputSizeLimit(t *testing.T) {
	const big = 65536 // 65536^2 = 2^32 > 2^28 (16 GiB float32 — tanpa perbaikan dialokasikan!)
	// [1, 65536] + [65536, 1] -> broadcast [65536, 65536].
	aVals := make([]float32, big)
	a, code := TensorFromF32(aVals, []int32{1, big})
	if code != CodeOK {
		t.Fatalf("tensor A: code %d", code)
	}
	defer TensorFree(a)
	bVals := make([]float32, big)
	b, code := TensorFromF32(bVals, []int32{big, 1})
	if code != CodeOK {
		t.Fatalf("tensor B: code %d", code)
	}
	defer TensorFree(b)
	h, code := AddF32(a, b)
	if code != CodeSizeLimit || h != 0 {
		t.Fatalf("broadcast overflow: handle %d code %d, want 0/%d", h, code, CodeSizeLimit)
	}
	// Matmul [65536,1] x [1,65536] -> output [65536,65536] = 2^32 elemen.
	// (Perhatikan urutan: [1,65536] x [65536,1] justru output [1,1] yang
	// sah — kasus overflow membutuhkan M=N=65536 dengan K=1.)
	h, code = MatMulF32(b, a)
	if code != CodeSizeLimit || h != 0 {
		t.Fatalf("matmul overflow: handle %d code %d, want 0/%d", h, code, CodeSizeLimit)
	}
	// Output matmul dalam batas tetap dieksekusi: [1,65536] x [65536,1] -> [1,1].
	h, code = MatMulF32(a, b)
	if code != CodeOK || h == 0 {
		t.Fatalf("matmul dalam batas: handle %d code %d", h, code)
	}
	if n, _ := TensorSize(h); n != 1 {
		t.Fatalf("matmul [1,1] size = %d, want 1", n)
	}
	TensorFree(h)
	// Batas tepat pada 2^28 masih diterima (broadcast kecil yang sah).
	smallA, code := TensorFromF32([]float32{1, 2, 3, 4}, []int32{1, 4})
	if code != CodeOK {
		t.Fatalf("small A: code %d", code)
	}
	defer TensorFree(smallA)
	row, code := TensorFromF32([]float32{1, 1, 1, 1}, []int32{4})
	if code != CodeOK {
		t.Fatalf("small row: code %d", code)
	}
	defer TensorFree(row)
	h, code = AddF32(smallA, row)
	if code != CodeOK || h == 0 {
		t.Fatalf("valid broadcast: handle %d code %d", h, code)
	}
	TensorFree(h)
}

func TestMatMulDifferential(t *testing.T) {
	ah := newTestTensor(t, []float32{1, 2, 3, 4, 5, 6}, 2, 3)
	bh := newTestTensor(t, []float32{7, 8, 9, 10, 11, 12}, 3, 2)
	defer func() {
		TensorFree(ah)
		TensorFree(bh)
	}()
	h, code := MatMulF32(ah, bh)
	if code != CodeOK || h == 0 {
		t.Fatalf("MatMulF32: code %d", code)
	}
	defer TensorFree(h)
	if rank, _ := TensorNDim(h); rank != 2 {
		t.Fatalf("matmul output rank = %d, want 2", rank)
	}
	got := readHandle(t, h)
	want := []float32{58, 64, 139, 154}
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("matmul[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestDTypeMismatchPaths(t *testing.T) {
	f32h := newTestTensor(t, []float32{1, 2, 3, 4}, 4)
	f64h := newTestTensorF64(t, []float64{1, 2, 3, 4}, 4)
	defer func() {
		TensorFree(f32h)
		TensorFree(f64h)
	}()
	if _, code := AddF64(f32h, f64h); code != CodeDTypeMismatch {
		t.Fatalf("AddF64 pada f32: code %d, want %d", code, CodeDTypeMismatch)
	}
	if _, code := AddF32(f32h, f64h); code != CodeDTypeMismatch {
		t.Fatalf("AddF32 dengan f64: code %d, want %d", code, CodeDTypeMismatch)
	}
	if _, code := ReluF64(f32h); code != CodeDTypeMismatch {
		t.Fatalf("ReluF64 pada f32: code %d, want %d", code, CodeDTypeMismatch)
	}
	if _, code := MatMulF64(f32h, f64h); code != CodeDTypeMismatch {
		t.Fatalf("MatMulF64 mixed: code %d, want %d", code, CodeDTypeMismatch)
	}
}

func TestErrorPaths(t *testing.T) {
	// Handle null/tak dikenal.
	if _, code := AddF32(0, 0); code != CodeInvalidHandle {
		t.Fatalf("null handle: code %d", code)
	}
	if _, code := AddF32(999999, 999999); code != CodeInvalidHandle {
		t.Fatalf("unknown handle: code %d", code)
	}
	if !strings.Contains(LastErrorSnapshot(), "handle") {
		t.Fatalf("last error = %q, want mention handle", LastErrorSnapshot())
	}

	// Batas ukuran: produk dimensi melebihi MaxTensorElements.
	if _, code := TensorFromF32(nil, []int32{65536, 4097}); code != CodeSizeLimit {
		t.Fatalf("size limit: code %d", code)
	}
	// Rank dan dimensi invalid.
	if _, code := TensorFromF32([]float32{1}, nil); code != CodeInvalidArg {
		t.Fatalf("rank 0: code %d", code)
	}
	if _, code := TensorFromF32([]float32{1}, make([]int32, MaxShapeRank+1)); code != CodeInvalidArg {
		t.Fatalf("rank > max: code %d", code)
	}
	if _, code := TensorFromF32([]float32{1}, []int32{0}); code != CodeInvalidArg {
		t.Fatalf("dim 0: code %d", code)
	}
	if _, code := TensorFromF32([]float32{1, 2}, []int32{1}); code != CodeInvalidArg {
		t.Fatalf("count mismatch: code %d", code)
	}

	// Buffer keluaran terlalu kecil.
	ah := newTestTensor(t, []float32{1, 2, 3, 4}, 4)
	defer TensorFree(ah)
	if code := TensorToF32(ah, make([]float32, 2)); code != CodeInvalidArg {
		t.Fatalf("to_f32 buffer kecil: code %d", code)
	}
	if _, code := TensorShape(ah, nil); code != CodeInvalidArg {
		t.Fatalf("shape buffer kecil: code %d", code)
	}

	// RecordPanic → snapshot memuat pesan panic.
	RecordPanic("boom-test")
	if snap := LastErrorSnapshot(); !strings.Contains(snap, "boom-test") {
		t.Fatalf("panic snapshot = %q", snap)
	}
}

func TestConcurrentOps(t *testing.T) {
	// xh dibaca bersama oleh semua goroutine (handle immutabel); setiap
	// goroutine membuat dan membebaskan handle-nya sendiri.
	xh := newTestTensor(t, []float32{1, 2, 3, 4}, 4)
	defer TensorFree(xh)

	const goroutines = 8
	failed := make([]int32, goroutines)
	var wg sync.WaitGroup
	for g := range goroutines {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			local, code := TensorFromF32([]float32{float32(g), 1, 2, 3}, []int32{4})
			if code != CodeOK {
				failed[g] = 1
				return
			}
			defer TensorFree(local)
			sum, code := AddF32(local, xh)
			if code != CodeOK {
				failed[g] = 1
				return
			}
			defer TensorFree(sum)
			vals := make([]float32, 4)
			if code := TensorToF32(sum, vals); code != CodeOK {
				failed[g] = 1
				return
			}
			if vals[0] != float32(g)+1 || vals[3] != 7 {
				failed[g] = 1
			}
		}(g)
	}
	wg.Wait()
	for g, f := range failed {
		if f != 0 {
			t.Fatalf("goroutine %d gagal", g)
		}
	}
}
