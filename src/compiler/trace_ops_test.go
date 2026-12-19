package compiler

import (
	"context"
	"math"
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestTracerSimpleOpsRecordOps memverifikasi method Tracer untuk op elementwise
// dan reduksi baru (Sub/Div/Sigmoid/Tanh/Exp/Log/Sqrt/Sum/Mean) merekam node IR
// dengan Op yang benar ke dalam graph hasil Capture.
func TestTracerSimpleOpsRecordOps(t *testing.T) {
	g, err := Capture("simple-ops", func(tr *Tracer) {
		x := tr.Input(dtype.Float32, []int64{4})
		y := tr.Input(dtype.Float32, []int64{4})
		// Rantai: Sigmoid -> Sigmoid -> Exp -> Sub -> Div -> Mean (output).
		tr.Output(tr.Mean(tr.Div(tr.Sub(tr.Exp(tr.Sigmoid(tr.Sigmoid(x))), y), x)))
		// Op sederhana lain direkam sebagai node (output tidak dikonsumsi).
		tr.Tanh(x)
		tr.Log(x)
		tr.Sqrt(x)
		tr.Sum(x)
	})
	if err != nil {
		t.Fatalf("Capture: %v", err)
	}
	ops := map[OpType]bool{}
	for _, n := range g.Nodes() {
		ops[n.Op] = true
	}
	for _, want := range []OpType{OpSub, OpDiv, OpExp, OpMean, OpTanh, OpSigmoid, OpLog, OpSqrt, OpSum} {
		if !ops[want] {
			t.Errorf("op %q tidak direkam tracer", want)
		}
	}
}

// TestTracerAttrOpsRecordAttrs memverifikasi wrapper op ber-atribut
// (Softmax/Reshape/Transpose/Concat/LayerNorm) merekam Op dan atribut yang benar.
func TestTracerAttrOpsRecordAttrs(t *testing.T) {
	g, err := Capture("attr-ops", func(tr *Tracer) {
		x := tr.Input(dtype.Float32, []int64{2, 3})
		a := tr.Input(dtype.Float32, []int64{2, 3})
		b := tr.Input(dtype.Float32, []int64{2, 3})
		gamma := tr.Input(dtype.Float32, []int64{3})
		beta := tr.Input(dtype.Float32, []int64{3})
		tr.Output(tr.Softmax(x, 1))
		tr.Reshape(x, []int{6})
		tr.Transpose(x, []int{1, 0})
		tr.Concat(a, b, 1)
		tr.LayerNorm(x, gamma, beta, 1e-5)
	})
	if err != nil {
		t.Fatalf("Capture: %v", err)
	}
	byOp := map[OpType]*Node{}
	for _, n := range g.Nodes() {
		if _, ok := byOp[n.Op]; !ok {
			byOp[n.Op] = n
		}
	}
	check := func(op OpType) *Node {
		t.Helper()
		n, ok := byOp[op]
		if !ok {
			t.Errorf("op %q tidak direkam", op)
		}
		return n
	}
	if n := check(OpSoftmax); n != nil {
		if axis, ok := n.Attrs[AttrAxis].(int); !ok || axis != 1 {
			t.Errorf("Softmax AttrAxis = %v, want int 1", n.Attrs[AttrAxis])
		}
	}
	if n := check(OpReshape); n != nil {
		if shape, ok := n.Attrs[AttrShape].([]int); !ok || !reflect.DeepEqual(shape, []int{6}) {
			t.Errorf("Reshape AttrShape = %v, want []int{6}", n.Attrs[AttrShape])
		}
	}
	if n := check(OpTranspose); n != nil {
		if perm, ok := n.Attrs[AttrPerm].([]int); !ok || !reflect.DeepEqual(perm, []int{1, 0}) {
			t.Errorf("Transpose AttrPerm = %v, want []int{1 0}", n.Attrs[AttrPerm])
		}
	}
	if n := check(OpConcat); n != nil {
		if axis, ok := n.Attrs[AttrAxis].(int); !ok || axis != 1 {
			t.Errorf("Concat AttrAxis = %v, want int 1", n.Attrs[AttrAxis])
		}
	}
	if n := check(OpLayerNorm); n != nil {
		if eps, ok := n.Attrs[AttrEpsilon].(float64); !ok || eps != 1e-5 {
			t.Errorf("LayerNorm AttrEpsilon = %v, want 1e-5", n.Attrs[AttrEpsilon])
		}
		if len(n.Inputs) != 3 {
			t.Errorf("LayerNorm inputs = %d, want 3 (x, gamma, beta)", len(n.Inputs))
		}
	}
}

// TestTracerApplyWithAttrsGeneric memverifikasi entry point generik
// ApplyWithAttrs merekam op ber-atribut (SumAxes) beserta atributnya, dan
// inferensi shape output benar.
func TestTracerApplyWithAttrsGeneric(t *testing.T) {
	var out *Value
	g, err := Capture("apply-attrs", func(tr *Tracer) {
		x := tr.Input(dtype.Float32, []int64{2, 3})
		out = tr.ApplyWithAttrs(OpSumAxes, NodeAttrs{AttrAxes: []int{1}}, x)
		tr.Output(out)
	})
	if err != nil {
		t.Fatalf("Capture: %v", err)
	}
	var found *Node
	for _, n := range g.Nodes() {
		if n.Op == OpSumAxes {
			found = n
		}
	}
	if found == nil {
		t.Fatal("SumAxes tidak direkam")
	}
	if axes, ok := found.Attrs[AttrAxes].([]int); !ok || !reflect.DeepEqual(axes, []int{1}) {
		t.Errorf("SumAxes AttrAxes = %v, want []int{1}", found.Attrs[AttrAxes])
	}
	if out.Shape == nil || len(out.Shape) != 1 || out.Shape[0] != 2 {
		t.Errorf("SumAxes output shape = %v, want [2]", out.Shape)
	}
}

// TestTracerConv2DAxesGatherRecord memverifikasi wrapper Conv2D/SumAxes/
// MeanAxes/Gather merekam Op, atribut, dan shape inferensi yang benar.
func TestTracerConv2DAxesGatherRecord(t *testing.T) {
	var convOut, sumOut, meanOut, gatherOut *Value
	g, err := Capture("conv-axes-gather", func(tr *Tracer) {
		x := tr.Input(dtype.Float32, []int64{1, 1, 4, 4})
		k := tr.Input(dtype.Float32, []int64{1, 1, 3, 3})
		convOut = tr.Conv2D(x, k, []int{1, 1}, []int{0, 0}, []int{1, 1}, 1)
		a := tr.Input(dtype.Float32, []int64{2, 3})
		sumOut = tr.SumAxes(a, []int{1}, false)
		meanOut = tr.MeanAxes(a, []int{0}, true)
		tbl := tr.Input(dtype.Float32, []int64{3, 2})
		idx := tr.Input(dtype.Int64, []int64{2})
		gatherOut = tr.Gather(tbl, idx)
		tr.Output(convOut)
	})
	if err != nil {
		t.Fatalf("Capture: %v", err)
	}
	// Shape inferensi output. Konvolusi 4x4 dengan kernel 3x3, padding 0,
	// stride 1 menghasilkan 2x2 (posisi penempatan kernel: 2x2).
	if !equalInt64s(convOut.Shape, []int64{1, 1, 2, 2}) {
		t.Errorf("Conv2D output shape = %v, want [1 1 2 2]", convOut.Shape)
	}
	if !equalInt64s(sumOut.Shape, []int64{2}) {
		t.Errorf("SumAxes output shape = %v, want [2]", sumOut.Shape)
	}
	if !equalInt64s(meanOut.Shape, []int64{1, 3}) {
		t.Errorf("MeanAxes output shape = %v, want [1 3]", meanOut.Shape)
	}
	if !equalInt64s(gatherOut.Shape, []int64{2, 2}) {
		t.Errorf("Gather output shape = %v, want [2 2]", gatherOut.Shape)
	}
	byOp := map[OpType]*Node{}
	for _, n := range g.Nodes() {
		if _, ok := byOp[n.Op]; !ok {
			byOp[n.Op] = n
		}
	}
	if n := byOp[OpConv2D]; n == nil {
		t.Error("Conv2D tidak direkam")
	} else {
		if s, ok := n.Attrs[AttrStride].([]int); !ok || !reflect.DeepEqual(s, []int{1, 1}) {
			t.Errorf("Conv2D AttrStride = %v, want [1 1]", n.Attrs[AttrStride])
		}
		if p, ok := n.Attrs[AttrPadding].([]int); !ok || !reflect.DeepEqual(p, []int{0, 0}) {
			t.Errorf("Conv2D AttrPadding = %v, want [0 0]", n.Attrs[AttrPadding])
		}
		if d, ok := n.Attrs[AttrDilation].([]int); !ok || !reflect.DeepEqual(d, []int{1, 1}) {
			t.Errorf("Conv2D AttrDilation = %v, want [1 1]", n.Attrs[AttrDilation])
		}
		if gr, ok := n.Attrs[AttrGroups].(int); !ok || gr != 1 {
			t.Errorf("Conv2D AttrGroups = %v, want int 1", n.Attrs[AttrGroups])
		}
	}
	if n := byOp[OpSumAxes]; n == nil {
		t.Error("SumAxes tidak direkam")
	} else if ax, ok := n.Attrs[AttrAxes].([]int); !ok || !reflect.DeepEqual(ax, []int{1}) {
		t.Errorf("SumAxes AttrAxes = %v, want [1]", n.Attrs[AttrAxes])
	}
	if n := byOp[OpMeanAxes]; n == nil {
		t.Error("MeanAxes tidak direkam")
	} else if kd, ok := n.Attrs[AttrKeepDims].(bool); !ok || !kd {
		t.Errorf("MeanAxes AttrKeepDims = %v, want true", n.Attrs[AttrKeepDims])
	}
	if byOp[OpGather] == nil {
		t.Error("Gather tidak direkam")
	}
}

// TestCaptureSumAxesExecute menjalankan SumAxes lewat tracer + RunEager dan
// membandingkan dengan jumlah baris referensi.
func TestCaptureSumAxesExecute(t *testing.T) {
	var x, out *Value
	g, err := Capture("sumaxes-exec", func(tr *Tracer) {
		x = tr.Input(dtype.Float32, []int64{2, 3})
		out = tr.Output(tr.SumAxes(x, []int{1}, false))
	})
	if err != nil {
		t.Fatalf("Capture: %v", err)
	}
	if !equalInt64s(out.Shape, []int64{2}) {
		t.Fatalf("output shape = %v, want [2]", out.Shape)
	}
	xVals := []float32{1, 2, 3, 4, 5, 6}
	tx, err := tensor.From[float32](xVals, 2, 3)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer tx.Close()
	outs, err := RunEager(context.Background(), g, map[ValueID]any{x.ID: tx})
	if err != nil {
		t.Fatalf("RunEager: %v", err)
	}
	outT, ok := outs[out.ID]
	if !ok {
		t.Fatal("output tidak ditemukan")
	}
	got, rerr := tensor.Read[float32](outT)
	if rerr != nil {
		t.Fatalf("read output: %v", rerr)
	}
	want := []float32{6, 15}
	if len(got) != 2 || got[0] != want[0] || got[1] != want[1] {
		t.Errorf("SumAxes = %v, want %v", got, want)
	}
	outT.Close()
}

// TestCaptureNewOpsExecute menjalankan graph hasil Capture yang memakai method
// tracer baru (Sum + Sigmoid) lewat RunEager dan membandingkan dengan referensi
// eksak, membuktikan graph terekam dapat dieksekusi benar end-to-end.
func TestCaptureNewOpsExecute(t *testing.T) {
	var x *Value
	var outSum, outSig *Value
	g, err := Capture("new-ops-exec", func(tr *Tracer) {
		x = tr.Input(dtype.Float32, []int64{4})
		outSum = tr.Output(tr.Sum(x))
		outSig = tr.Output(tr.Sigmoid(x))
	})
	if err != nil {
		t.Fatalf("Capture: %v", err)
	}
	xVals := []float32{1, 2, 3, 4}
	tx, err := tensor.From[float32](xVals, 4)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer tx.Close()
	outs, err := RunEager(context.Background(), g, map[ValueID]any{x.ID: tx})
	if err != nil {
		t.Fatalf("RunEager: %v", err)
	}
	sumT, ok := outs[outSum.ID]
	if !ok {
		t.Fatal("output Sum tidak ditemukan")
	}
	sumVals, rerr := tensor.Read[float32](sumT)
	if rerr != nil {
		t.Fatalf("read sum: %v", rerr)
	}
	if len(sumVals) != 1 || sumVals[0] != 10 {
		t.Errorf("Sum = %v, want [10]", sumVals)
	}
	sumT.Close()

	sigT, ok := outs[outSig.ID]
	if !ok {
		t.Fatal("output Sigmoid tidak ditemukan")
	}
	sigVals, rerr := tensor.Read[float32](sigT)
	if rerr != nil {
		t.Fatalf("read sigmoid: %v", rerr)
	}
	if len(sigVals) != len(xVals) {
		t.Fatalf("Sigmoid len = %d, want %d", len(sigVals), len(xVals))
	}
	for i, v := range sigVals {
		want := float32(1.0 / (1.0 + math.Exp(float64(-xVals[i]))))
		if math.Abs(float64(v-want)) > 1e-5 {
			t.Errorf("Sigmoid[%d] = %v, want %v", i, v, want)
		}
	}
	sigT.Close()
}
