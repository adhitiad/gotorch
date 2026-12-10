package compiler

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func f32s(values []float64) []float32 {
	out := make([]float32, len(values))
	for i, v := range values {
		out[i] = float32(v)
	}
	return out
}

func runUnaryGraph(t *testing.T, g *Graph, inID ValueID, values []float64, shape ...int64) *tensor.Tensor {
	t.Helper()
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	inTensor, err := tensor.From[float32](f32s(values), shape...)
	if err != nil {
		t.Fatalf("tensor input: %v", err)
	}
	defer inTensor.Close()
	outs, err := RunCPU(context.Background(), g, map[ValueID]any{inID: inTensor})
	if err != nil {
		t.Fatalf("RunCPU: %v", err)
	}
	return firstOutputTensor(t, outs)
}

func unaryGraph(t *testing.T, op OpType, attrs NodeAttrs, inShape []int64) (*Graph, ValueID) {
	t.Helper()
	g := NewGraph("t52-unary")
	v, err := g.AddValue(dtype.Float32, inShape)
	if err != nil {
		t.Fatalf("AddValue: %v", err)
	}
	n, err := g.AddNodeWithAttrs(op, attrs, v)
	if err != nil {
		t.Fatalf("AddNode %s: %v", op, err)
	}
	if _, err := g.AddNode(OpOutput, n.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	return g, v.ID
}

func assertTensorDims(t *testing.T, got *tensor.Tensor, want []int64) {
	t.Helper()
	meta, err := got.Metadata()
	if err != nil {
		t.Fatalf("Metadata: %v", err)
	}
	if !equalInt64s(meta.Shape().Dims(), want) {
		t.Fatalf("tensor dims = %v, want %v", meta.Shape().Dims(), want)
	}
}

func TestBatchedMatMulExecution(t *testing.T) {
	g := NewGraph("t52-batched-matmul")
	a, _ := g.AddValue(dtype.Float32, []int64{2, 2, 2})
	b, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	mm, err := g.AddNode(OpMatMul, a, b)
	if err != nil {
		t.Fatalf("AddNode matmul: %v", err)
	}
	if _, err := g.AddNode(OpOutput, mm.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	if !equalInt64s(mm.Outputs[0].Shape, []int64{2, 2, 2}) {
		t.Fatalf("batched matmul shape = %v, want [2 2 2]", mm.Outputs[0].Shape)
	}
	ta, err := tensor.From[float32](f32s([]float64{1, 0, 0, 1, 1, 2, 3, 4}), 2, 2, 2)
	if err != nil {
		t.Fatalf("tensor a: %v", err)
	}
	defer ta.Close()
	tb, err := tensor.From[float32](f32s([]float64{1, 1, 1, 1}), 2, 2)
	if err != nil {
		t.Fatalf("tensor b: %v", err)
	}
	defer tb.Close()
	outs, err := RunCPU(context.Background(), g, map[ValueID]any{a.ID: ta, b.ID: tb})
	if err != nil {
		t.Fatalf("RunCPU batched matmul: %v", err)
	}
	want, err := tensor.From[float32](f32s([]float64{1, 1, 1, 1, 3, 3, 7, 7}), 2, 2, 2)
	if err != nil {
		t.Fatalf("tensor want: %v", err)
	}
	defer want.Close()
	assertTensorClose(t, firstOutputTensor(t, outs), want, 1e-5)
}

func TestReductionExecution(t *testing.T) {
	g, inID := unaryGraph(t, OpSum, nil, []int64{2, 3})
	got := runUnaryGraph(t, g, inID, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	assertTensorDims(t, got, []int64{})
	want, _ := tensor.From[float32]([]float32{21}, 1)
	defer want.Close()
	assertTensorClose(t, got, want, 1e-5)

	g2, inID2 := unaryGraph(t, OpSumAxes, NodeAttrs{AttrAxes: []int{1}}, []int64{2, 3})
	got2 := runUnaryGraph(t, g2, inID2, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	assertTensorDims(t, got2, []int64{2})
	want2, _ := tensor.From[float32]([]float32{6, 15}, 2)
	defer want2.Close()
	assertTensorClose(t, got2, want2, 1e-5)

	g3, inID3 := unaryGraph(t, OpMeanAxes, NodeAttrs{AttrAxes: []int{0}, AttrKeepDims: true}, []int64{2, 3})
	got3 := runUnaryGraph(t, g3, inID3, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	assertTensorDims(t, got3, []int64{1, 3})
	want3, _ := tensor.From[float32]([]float32{2.5, 3.5, 4.5}, 1, 3)
	defer want3.Close()
	assertTensorClose(t, got3, want3, 1e-5)
}

func TestTransposeReshapeExecution(t *testing.T) {
	g, inID := unaryGraph(t, OpTranspose, NodeAttrs{AttrPerm: []int{1, 0}}, []int64{2, 3})
	got := runUnaryGraph(t, g, inID, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	assertTensorDims(t, got, []int64{3, 2})
	want, _ := tensor.From[float32](f32s([]float64{1, 4, 2, 5, 3, 6}), 3, 2)
	defer want.Close()
	assertTensorClose(t, got, want, 1e-5)

	g2, inID2 := unaryGraph(t, OpReshape, NodeAttrs{AttrShape: []int{3, 2}}, []int64{2, 3})
	got2 := runUnaryGraph(t, g2, inID2, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	assertTensorDims(t, got2, []int64{3, 2})
	want2, _ := tensor.From[float32](f32s([]float64{1, 2, 3, 4, 5, 6}), 3, 2)
	defer want2.Close()
	assertTensorClose(t, got2, want2, 1e-5)
}

// TestUnaryActivationOpsExecution membuktikan dispatch compiled dan
// eager untuk op unary yang ditambahkan pada T29.2 (sigmoid/tanh/exp/log)
// terhadap rumus matematika langsung.
func TestUnaryActivationOpsExecution(t *testing.T) {
	cases := []struct {
		op   OpType
		in   []float64
		want func(float64) float64
	}{
		{OpSigmoid, []float64{-1, 0, 1}, func(x float64) float64 { return 1 / (1 + math.Exp(-x)) }},
		{OpTanh, []float64{-1, 0.25, 1}, math.Tanh},
		{OpExp, []float64{-1, 0, 0.5}, math.Exp},
		{OpLog, []float64{0.5, 1, 2}, math.Log},
	}
	for _, tc := range cases {
		wantVals := make([]float64, len(tc.in))
		for i, v := range tc.in {
			wantVals[i] = tc.want(v)
		}
		want, err := tensor.From[float32](f32s(wantVals), 3)
		if err != nil {
			t.Fatal(err)
		}
		defer want.Close()

		g, inID := unaryGraph(t, tc.op, nil, []int64{3})
		got := runUnaryGraph(t, g, inID, tc.in, 3)
		defer got.Close()
		assertTensorDims(t, got, []int64{3})
		assertTensorClose(t, got, want, 1e-5)

		// Jalur eager (RunEager) memakai kernel yang sama.
		g2, inID2 := unaryGraph(t, tc.op, nil, []int64{3})
		if err := AssignInferredOutputs(g2); err != nil {
			t.Fatalf("AssignInferredOutputs %s: %v", tc.op, err)
		}
		inTensor, err := tensor.From[float32](f32s(tc.in), 3)
		if err != nil {
			t.Fatal(err)
		}
		defer inTensor.Close()
		eagerOuts, err := RunEager(context.Background(), g2, map[ValueID]any{inID2: inTensor})
		if err != nil {
			t.Fatalf("RunEager %s: %v", tc.op, err)
		}
		eagerGot := firstOutputTensor(t, eagerOuts)
		defer eagerGot.Close()
		assertTensorClose(t, eagerGot, want, 1e-5)
	}
}

// TestSubDivSqrtExecution membuktikan dispatch compiled dan eager untuk
// op sub/div/sqrt yang ditambahkan pada T29.3 terhadap rumus langsung.
func TestSubDivSqrtExecution(t *testing.T) {
	// sqrt unary (jalur RunCPU melalui helper yang sama dengan op unary lain).
	g, inID := unaryGraph(t, OpSqrt, nil, []int64{3})
	got := runUnaryGraph(t, g, inID, []float64{0, 1, 4}, 3)
	defer got.Close()
	wantSqrt, err := tensor.From[float32]([]float32{0, 1, 2}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer wantSqrt.Close()
	assertTensorDims(t, got, []int64{3})
	assertTensorClose(t, got, wantSqrt, 1e-5)

	binaryCases := []struct {
		op    OpType
		a, b  []float64
		apply func(x, y float64) float64
	}{
		{OpSub, []float64{5, -1, 0.5}, []float64{2, 4, 0.25}, func(x, y float64) float64 { return x - y }},
		{OpDiv, []float64{1, 2, -3}, []float64{2, 0.5, -1.5}, func(x, y float64) float64 { return x / y }},
	}
	for _, tc := range binaryCases {
		wantVals := make([]float64, len(tc.a))
		for i := range tc.a {
			wantVals[i] = tc.apply(tc.a[i], tc.b[i])
		}
		want, err := tensor.From[float32](f32s(wantVals), 3)
		if err != nil {
			t.Fatal(err)
		}
		defer want.Close()

		build := func() (*Graph, ValueID, ValueID) {
			bg := NewGraph("t52-binary")
			x, err := bg.AddValue(dtype.Float32, []int64{3})
			if err != nil {
				t.Fatal(err)
			}
			y, err := bg.AddValue(dtype.Float32, []int64{3})
			if err != nil {
				t.Fatal(err)
			}
			n, err := bg.AddNode(tc.op, x, y)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := bg.AddNode(OpOutput, n.Outputs[0]); err != nil {
				t.Fatal(err)
			}
			if err := AssignInferredOutputs(bg); err != nil {
				t.Fatal(err)
			}
			return bg, x.ID, y.ID
		}
		// RunCPU dan RunEager sinkron membaca input selama panggilan;
		// bungkus agar tensor input tetap hidup selama panggilan.
		runBoth := func(run func(*Graph, map[ValueID]any) (map[ValueID]*tensor.Tensor, error)) *tensor.Tensor {
			bg, xID, yID := build()
			ta, err := tensor.From[float32](f32s(tc.a), 3)
			if err != nil {
				t.Fatal(err)
			}
			defer ta.Close()
			tb, err := tensor.From[float32](f32s(tc.b), 3)
			if err != nil {
				t.Fatal(err)
			}
			defer tb.Close()
			outs, err := run(bg, map[ValueID]any{xID: ta, yID: tb})
			if err != nil {
				t.Fatal(err)
			}
			return firstOutputTensor(t, outs)
		}
		compiled := runBoth(func(bg *Graph, in map[ValueID]any) (map[ValueID]*tensor.Tensor, error) {
			return RunCPU(context.Background(), bg, in)
		})
		defer compiled.Close()
		assertTensorClose(t, compiled, want, 1e-5)

		eager := runBoth(func(bg *Graph, in map[ValueID]any) (map[ValueID]*tensor.Tensor, error) {
			return RunEager(context.Background(), bg, in)
		})
		defer eager.Close()
		assertTensorClose(t, eager, want, 1e-5)
	}
}

func TestConvSoftmaxExecution(t *testing.T) {
	g := NewGraph("t52-conv")
	x, _ := g.AddValue(dtype.Float32, []int64{1, 1, 3, 3})
	w, _ := g.AddValue(dtype.Float32, []int64{1, 1, 2, 2})
	conv, err := g.AddNodeWithAttrs(OpConv2D, NodeAttrs{AttrPadding: []int{1, 1}}, x, w)
	if err != nil {
		t.Fatalf("AddNode conv: %v", err)
	}
	if _, err := g.AddNode(OpOutput, conv.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs conv: %v", err)
	}
	_ = conv
	xt, err := tensor.From[float32](f32s([]float64{1, 2, 3, 4, 5, 6, 7, 8, 9}), 1, 1, 3, 3)
	if err != nil {
		t.Fatalf("tensor x: %v", err)
	}
	defer xt.Close()
	wt, err := tensor.From[float32](f32s([]float64{1, 1, 1, 1}), 1, 1, 2, 2)
	if err != nil {
		t.Fatalf("tensor w: %v", err)
	}
	defer wt.Close()
	outs, err := RunCPU(context.Background(), g, map[ValueID]any{x.ID: xt, w.ID: wt})
	if err != nil {
		t.Fatalf("RunCPU conv: %v", err)
	}
	gotConv := firstOutputTensor(t, outs)
	assertTensorDims(t, gotConv, []int64{1, 1, 4, 4})
	wantConv, _ := tensor.From[float32](f32s([]float64{
		1, 3, 5, 3,
		5, 12, 16, 9,
		11, 24, 28, 15,
		7, 15, 17, 9,
	}), 1, 1, 4, 4)
	defer wantConv.Close()
	assertTensorClose(t, gotConv, wantConv, 1e-5)

	g2, inID := unaryGraph(t, OpSoftmax, nil, []int64{2, 3})
	gotSoft := runUnaryGraph(t, g2, inID, []float64{1, 2, 3, 0, 0, 0}, 2, 3)
	sum := math.Exp(-2) + math.Exp(-1) + 1
	wantSoft, _ := tensor.From[float32]([]float32{
		float32(math.Exp(-2) / sum), float32(math.Exp(-1) / sum), float32(1 / sum),
		1.0 / 3, 1.0 / 3, 1.0 / 3,
	}, 2, 3)
	defer wantSoft.Close()
	assertTensorClose(t, gotSoft, wantSoft, 1e-6)
}

func TestNewOpsInferenceNegatives(t *testing.T) {
	cases := []struct {
		name  string
		op    OpType
		attrs NodeAttrs
		in    []int64
	}{
		{"transpose_missing_perm", OpTranspose, nil, []int64{2, 3}},
		{"transpose_dup_perm", OpTranspose, NodeAttrs{AttrPerm: []int{0, 0}}, []int64{2, 3}},
		{"reshape_numel_mismatch", OpReshape, NodeAttrs{AttrShape: []int{4}}, []int64{2, 3}},
		{"reshape_negative_dim", OpReshape, NodeAttrs{AttrShape: []int{-1, 6}}, []int64{2, 3}},
		{"sum_axes_out_of_range", OpSumAxes, NodeAttrs{AttrAxes: []int{5}}, []int64{2, 3}},
		{"softmax_axis_out_of_range", OpSoftmax, NodeAttrs{AttrAxis: 7}, []int64{2, 3}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			g := NewGraph("t52-neg-" + tc.name)
			v, _ := g.AddValue(dtype.Float32, tc.in)
			n, err := g.AddNodeWithAttrs(tc.op, tc.attrs, v)
			if err != nil {
				// Construction rejection also satisfies the negative case
				// for ops whose arity is checked at AddNode time.
				return
			}
			if _, err := InferNodeOutput(n); err == nil {
				t.Fatalf("%s should fail inference", tc.name)
			}
		})
	}

	t.Run("conv_channel_mismatch", func(t *testing.T) {
		g := NewGraph("t52-conv-neg")
		x, _ := g.AddValue(dtype.Float32, []int64{1, 1, 3, 3})
		w, _ := g.AddValue(dtype.Float32, []int64{1, 2, 2, 2})
		n, err := g.AddNode(OpConv2D, x, w)
		if err != nil {
			t.Fatalf("AddNode conv: %v", err)
		}
		if _, err := InferNodeOutput(n); err == nil {
			t.Fatal("conv channel mismatch should fail inference")
		}
	})
}

func TestBatchedMatMulConstantFold(t *testing.T) {
	g := NewGraph("t52-batched-fold")
	a, _ := g.AddValue(dtype.Float32, []int64{2, 2, 2})
	b, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	if err := g.SetConstantValue(a.ID, []float64{1, 0, 0, 1, 1, 2, 3, 4}); err != nil {
		t.Fatalf("SetConstantValue a: %v", err)
	}
	if err := g.SetConstantValue(b.ID, []float64{1, 1, 1, 1}); err != nil {
		t.Fatalf("SetConstantValue b: %v", err)
	}
	if _, err := g.AddNode(OpMatMul, a, b); err != nil {
		t.Fatalf("AddNode matmul: %v", err)
	}
	if err := ConstantFold(g); err != nil {
		t.Fatalf("ConstantFold batched matmul: %v", err)
	}
	want := []float64{1, 1, 1, 1, 3, 3, 7, 7}
	found := false
	for _, node := range g.Nodes() {
		if node.Op != OpConstant {
			continue
		}
		data, ok := g.GetConstantValue(node.Outputs[0].ID)
		if !ok || len(data) != len(want) {
			continue
		}
		match := true
		for i := range want {
			if data[i] != want[i] {
				match = false
			}
		}
		found = found || match
	}
	if !found {
		t.Fatalf("batched fold result %v not found", want)
	}
}
