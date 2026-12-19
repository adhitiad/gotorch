package cabi

import (
	"math"
	"strings"
	"sync"
	"testing"
)

// graphFixture adalah handle graph + value yang dipakai tes.
type graphFixture struct {
	graph, xVal, yVal, sumVal, reluVal, totalVal, outVal uint64
}

// buildSumGraph membangun x,y [4] -> Add -> Relu -> Sum -> Output (f32).
func buildSumGraph(t *testing.T) graphFixture {
	t.Helper()
	g, code := GraphNew("test-sum")
	if code != CodeOK {
		t.Fatalf("GraphNew: code %d", code)
	}
	x, code := GraphAddValue(g, DtypeFloat32, []int32{4})
	if code != CodeOK {
		t.Fatalf("GraphAddValue x: code %d", code)
	}
	y, code := GraphAddValue(g, DtypeFloat32, []int32{4})
	if code != CodeOK {
		t.Fatalf("GraphAddValue y: code %d", code)
	}
	sum, code := GraphAddNode(g, GraphOpAdd, []uint64{x, y})
	if code != CodeOK {
		t.Fatalf("GraphAddNode add: code %d", code)
	}
	relu, code := GraphAddNode(g, GraphOpRelu, []uint64{sum})
	if code != CodeOK {
		t.Fatalf("GraphAddNode relu: code %d", code)
	}
	total, code := GraphAddNode(g, GraphOpSum, []uint64{relu})
	if code != CodeOK {
		t.Fatalf("GraphAddNode sum: code %d", code)
	}
	out, code := GraphAddNode(g, GraphOpOutput, []uint64{total})
	if code != CodeOK {
		t.Fatalf("GraphAddNode output: code %d", code)
	}
	return graphFixture{graph: g, xVal: x, yVal: y, sumVal: sum, reluVal: relu, totalVal: total, outVal: out}
}

func sumInputs() (xh, yh uint64, close func()) {
	xh, _ = TensorFromF32([]float32{-2, -0.5, 0.5, 2}, []int32{4})
	yh, _ = TensorFromF32([]float32{1, 2, 0.5, -1}, []int32{4})
	return xh, yh, func() {
		TensorFree(xh)
		TensorFree(yh)
	}
}

// readHandle1 membacakan tensor hasil scalar ([1] elemen).
func readHandle1(t *testing.T, h uint64) float32 {
	t.Helper()
	n, code := TensorSize(h)
	if code != CodeOK || n != 1 {
		t.Fatalf("TensorSize = %d (code %d), want 1", n, code)
	}
	vals := make([]float32, 1)
	if code := TensorToF32(h, vals); code != CodeOK {
		t.Fatalf("TensorToF32: code %d", code)
	}
	return vals[0]
}

func TestGraphExecuteBasic(t *testing.T) {
	fx := buildSumGraph(t)
	defer TensorFree(fx.graph)
	xh, yh, closeInputs := sumInputs()
	defer closeInputs()

	// add=[-1,1.5,1,1] -> relu=[0,1.5,1,1] -> sum=3.5
	outH, code := GraphExecute(fx.graph,
		[]uint64{fx.xVal, fx.yVal}, []uint64{xh, yh}, []uint64{fx.outVal})
	if code != CodeOK || len(outH) != 1 {
		t.Fatalf("GraphExecute: code %d handles %d", code, len(outH))
	}
	defer TensorFree(outH[0])
	if got := readHandle1(t, outH[0]); got != 3.5 {
		t.Fatalf("sum = %v, want 3.5", got)
	}
	// Handle output juga bisa dibaca sebagai intermediate (relu) — dua
	// handle berbeda untuk ekstraksi value yang sama.
	reluH, code := GraphExecute(fx.graph,
		[]uint64{fx.xVal, fx.yVal}, []uint64{xh, yh}, []uint64{fx.reluVal})
	if code != CodeOK || len(reluH) != 1 {
		t.Fatalf("GraphExecute relu: code %d", code)
	}
	defer TensorFree(reluH[0])
	if n, _ := TensorSize(reluH[0]); n != 4 {
		t.Fatalf("relu output size = %d, want 4", n)
	}
}

func TestGraphCompileCacheAndMutation(t *testing.T) {
	fx := buildSumGraph(t)
	defer TensorFree(fx.graph)
	xh, yh, closeInputs := sumInputs()
	defer closeInputs()

	// Execute pertama (compile) + kedua (cache hit) harus konsisten.
	for i := 0; i < 2; i++ {
		outH, code := GraphExecute(fx.graph,
			[]uint64{fx.xVal, fx.yVal}, []uint64{xh, yh}, []uint64{fx.outVal})
		if code != CodeOK || len(outH) != 1 {
			t.Fatalf("execute %d: code %d", i, code)
		}
		if got := readHandle1(t, outH[0]); got != 3.5 {
			t.Fatalf("execute %d: sum = %v, want 3.5", i, got)
		}
		TensorFree(outH[0])
	}

	// Mutasi pasca-eksekusi membatalkan cache: tambah output relu, execute
	// ulang meminta kedua output — keduanya harus benar (recompile).
	reluOut, code := GraphAddNode(fx.graph, GraphOpOutput, []uint64{fx.reluVal})
	if code != CodeOK {
		t.Fatalf("GraphAddNode output relu (mutation): code %d", code)
	}
	outH, code := GraphExecute(fx.graph,
		[]uint64{fx.xVal, fx.yVal}, []uint64{xh, yh}, []uint64{fx.outVal, reluOut})
	if code != CodeOK || len(outH) != 2 {
		t.Fatalf("execute setelah mutasi: code %d handles %d", code, len(outH))
	}
	defer TensorFree(outH[0])
	defer TensorFree(outH[1])
	if got := readHandle1(t, outH[0]); got != 3.5 {
		t.Fatalf("sum setelah mutasi = %v, want 3.5", got)
	}
	if n, _ := TensorSize(outH[1]); n != 4 {
		t.Fatalf("relu setelah mutasi size = %d, want 4", n)
	}
}

func TestGraphReExecuteNewInputs(t *testing.T) {
	fx := buildSumGraph(t)
	defer TensorFree(fx.graph)

	// Input kedua: add=[1,1,1,1] -> relu=1 -> sum=4 (bukti binding per-execute).
	x2, _ := TensorFromF32([]float32{0, 0, 0, 0}, []int32{4})
	y2, _ := TensorFromF32([]float32{1, 1, 1, 1}, []int32{4})
	defer func() {
		TensorFree(x2)
		TensorFree(y2)
	}()
	outH, code := GraphExecute(fx.graph,
		[]uint64{fx.xVal, fx.yVal}, []uint64{x2, y2}, []uint64{fx.outVal})
	if code != CodeOK || len(outH) != 1 {
		t.Fatalf("execute input kedua: code %d", code)
	}
	defer TensorFree(outH[0])
	if got := readHandle1(t, outH[0]); got != 4 {
		t.Fatalf("sum input kedua = %v, want 4", got)
	}
}

func TestGraphFloat64(t *testing.T) {
	g, code := GraphNew("test-f64")
	if code != CodeOK {
		t.Fatalf("GraphNew: code %d", code)
	}
	defer TensorFree(g)
	x, code := GraphAddValue(g, DtypeFloat64, []int32{2})
	if code != CodeOK {
		t.Fatalf("GraphAddValue: code %d", code)
	}
	sig, code := GraphAddNode(g, GraphOpSigmoid, []uint64{x})
	if code != CodeOK {
		t.Fatalf("GraphAddNode sigmoid: code %d", code)
	}
	out, code := GraphAddNode(g, GraphOpOutput, []uint64{sig})
	if code != CodeOK {
		t.Fatalf("GraphAddNode output: code %d", code)
	}
	xh, _ := TensorFromF64([]float64{0, 2}, []int32{2})
	defer TensorFree(xh)
	outH, code := GraphExecute(g, []uint64{x}, []uint64{xh}, []uint64{out})
	if code != CodeOK || len(outH) != 1 {
		t.Fatalf("GraphExecute f64: code %d", code)
	}
	defer TensorFree(outH[0])
	vals := make([]float64, 2)
	if code := TensorToF64(outH[0], vals); code != CodeOK {
		t.Fatalf("TensorToF64: code %d", code)
	}
	want0 := 1.0 / (1.0 + math.Exp(-0))
	want1 := 1.0 / (1.0 + math.Exp(-2))
	if !approxEq64(vals[0], want0) || !approxEq64(vals[1], want1) {
		t.Fatalf("sigmoid f64 = %v, want [%v %v]", vals, want0, want1)
	}
}

func TestGraphErrorPaths(t *testing.T) {
	fx := buildSumGraph(t)
	xh, yh, closeInputs := sumInputs()
	defer closeInputs()

	// Kode op tak dikenal.
	if _, code := GraphAddNode(fx.graph, 77, nil); code != CodeInvalidArg {
		t.Fatalf("op code 77: code %d, want %d", code, CodeInvalidArg)
	}
	// Value dari graph lain.
	other, code := GraphNew("other")
	if code != CodeOK {
		t.Fatalf("GraphNew other: code %d", code)
	}
	defer TensorFree(other)
	otherX, code := GraphAddValue(other, DtypeFloat32, []int32{4})
	if code != CodeOK {
		t.Fatalf("GraphAddValue other: code %d", code)
	}
	if _, code := GraphAddNode(fx.graph, GraphOpAdd, []uint64{fx.xVal, otherX}); code != CodeInvalidArg {
		t.Fatalf("node dengan value graph lain: code %d, want %d", code, CodeInvalidArg)
	}
	// Panjang array input tidak sama.
	if _, code := GraphExecute(fx.graph, []uint64{fx.xVal}, []uint64{xh, yh}, []uint64{fx.outVal}); code != CodeInvalidArg {
		t.Fatalf("panjang array input beda: code %d, want %d", code, CodeInvalidArg)
	}
	// Input graph tidak ter-bind.
	if _, code := GraphExecute(fx.graph, []uint64{fx.xVal}, []uint64{xh}, []uint64{fx.outVal}); code != CodeInvalidArg {
		t.Fatalf("input tak ter-bind: code %d, want %d", code, CodeInvalidArg)
	}
	// dtype binding mismatch.
	f64h, _ := TensorFromF64([]float64{1, 2, 3, 4}, []int32{4})
	defer TensorFree(f64h)
	if _, code := GraphExecute(fx.graph, []uint64{fx.xVal, fx.yVal}, []uint64{f64h, yh}, []uint64{fx.outVal}); code != CodeDTypeMismatch {
		t.Fatalf("binding f64 utk value f32: code %d, want %d", code, CodeDTypeMismatch)
	}
	// shape binding mismatch.
	badh, _ := TensorFromF32([]float32{1, 2, 3}, []int32{3})
	defer TensorFree(badh)
	if _, code := GraphExecute(fx.graph, []uint64{fx.xVal, fx.yVal}, []uint64{badh, yh}, []uint64{fx.outVal}); code != CodeShapeMismatch {
		t.Fatalf("binding shape salah: code %d, want %d", code, CodeShapeMismatch)
	}
	// output = value input (bukan hasil produksi).
	if _, code := GraphExecute(fx.graph, []uint64{fx.xVal, fx.yVal}, []uint64{xh, yh}, []uint64{fx.xVal}); code != CodeInvalidArg {
		t.Fatalf("output = input value: code %d, want %d", code, CodeInvalidArg)
	}
	// TensorFree pada handle graph value ditolak.
	if code := TensorFree(fx.sumVal); code != CodeInvalidArg {
		t.Fatalf("TensorFree graph value: code %d, want %d", code, CodeInvalidArg)
	}
	if !strings.Contains(LastErrorSnapshot(), "graph value") {
		t.Fatalf("last error = %q, want mention graph value", LastErrorSnapshot())
	}

	// Free graph → execute & value handle invalid, tanpa crash.
	if code := TensorFree(fx.graph); code != CodeOK {
		t.Fatalf("TensorFree graph: code %d", code)
	}
	if _, code := GraphExecute(fx.graph, []uint64{fx.xVal, fx.yVal}, []uint64{xh, yh}, []uint64{fx.outVal}); code != CodeInvalidHandle {
		t.Fatalf("execute setelah free: code %d, want %d", code, CodeInvalidHandle)
	}
	if _, code := GraphAddValue(fx.graph, DtypeFloat32, []int32{2}); code != CodeInvalidHandle {
		t.Fatalf("add value setelah free: code %d, want %d", code, CodeInvalidHandle)
	}
	if _, code := TensorSize(fx.outVal); code != CodeInvalidHandle {
		t.Fatalf("size value setelah free graph: code %d, want %d", code, CodeInvalidHandle)
	}
}

func TestGraphConcurrent(t *testing.T) {
	fx := buildSumGraph(t)
	defer TensorFree(fx.graph)

	const runs = 4
	failed := make([]int32, runs)
	var wg sync.WaitGroup
	for r := range runs {
		wg.Add(1)
		go func(r int) {
			defer wg.Done()
			// x=[r,r,r,r], y=[1,1,1,1] -> add=[r+1 x4] -> relu -> sum=4(r+1).
			xh, code := TensorFromF32([]float32{float32(r), float32(r), float32(r), float32(r)}, []int32{4})
			if code != CodeOK {
				failed[r] = 1
				return
			}
			defer TensorFree(xh)
			yh, code := TensorFromF32([]float32{1, 1, 1, 1}, []int32{4})
			if code != CodeOK {
				failed[r] = 1
				return
			}
			defer TensorFree(yh)
			outH, code := GraphExecute(fx.graph,
				[]uint64{fx.xVal, fx.yVal}, []uint64{xh, yh}, []uint64{fx.outVal})
			if code != CodeOK || len(outH) != 1 {
				failed[r] = 1
				return
			}
			defer TensorFree(outH[0])
			if got := readHandle1NoT(outH[0]); got != 4*float32(r+1) {
				failed[r] = 1
			}
		}(r)
	}
	wg.Wait()
	for r, f := range failed {
		if f != 0 {
			t.Fatalf("goroutine %d gagal", r)
		}
	}
}

// readHandle1NoT adalah varian tanpa *testing.T untuk dipakai dari goroutine.
func readHandle1NoT(h uint64) float32 {
	vals := make([]float32, 1)
	if code := TensorToF32(h, vals); code != CodeOK {
		return -1
	}
	return vals[0]
}
