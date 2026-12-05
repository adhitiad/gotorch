package compiler

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func equalInt64s(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestBroadcastInferenceElementwise(t *testing.T) {
	cases := []struct {
		name  string
		a, b  []int64
		want  []int64
		noErr bool
	}{
		{"row_broadcast", []int64{2, 1}, []int64{3}, []int64{2, 3}, false},
		{"leading_broadcast", []int64{3}, []int64{2, 3}, []int64{2, 3}, false},
		{"unit_broadcast", []int64{1}, []int64{2, 3}, []int64{2, 3}, false},
		{"multi_dim", []int64{2, 1, 3}, []int64{3, 3}, []int64{2, 3, 3}, false},
		{"zero_dim", []int64{0, 3}, []int64{3}, []int64{0, 3}, false},
		{"incompatible", []int64{2, 3}, []int64{4, 3}, nil, true},
		{"rank_incompatible", []int64{2, 3}, []int64{6}, nil, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			g := NewGraph("broadcast-" + tc.name)
			a, _ := g.AddValue(dtype.Float32, tc.a)
			b, _ := g.AddValue(dtype.Float32, tc.b)
			n, err := g.AddNode(OpAdd, a, b)
			if err != nil {
				t.Fatalf("AddNode: %v", err)
			}
			res, err := InferNodeOutput(n)
			if tc.noErr {
				if err == nil {
					t.Fatalf("broadcast %v + %v should fail", tc.a, tc.b)
				}
				return
			}
			if err != nil {
				t.Fatalf("InferNodeOutput: %v", err)
			}
			if !equalInt64s(res.Shape, tc.want) {
				t.Fatalf("broadcast %v + %v = %v, want %v", tc.a, tc.b, res.Shape, tc.want)
			}
			if res.DType != dtype.Float32 {
				t.Fatalf("dtype = %v, want float32", res.DType)
			}
		})
	}
}

func TestBroadcastValidationAndSemantics(t *testing.T) {
	g := NewGraph("broadcast-validate")
	a, _ := g.AddValue(dtype.Float32, []int64{2, 1})
	b, _ := g.AddValue(dtype.Float32, []int64{3})
	add, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if _, err := g.AddNode(OpOutput, add.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	if !equalInt64s(add.Outputs[0].Shape, []int64{2, 3}) {
		t.Fatalf("inferred shape = %v, want [2 3]", add.Outputs[0].Shape)
	}
	if err := g.ValidateSemantics(); err != nil {
		t.Fatalf("ValidateSemantics: %v", err)
	}
	add.Outputs[0].Shape = []int64{2, 1}
	if err := g.ValidateWithArity(); err == nil {
		t.Fatal("output shape disagreeing with broadcast result should fail validation")
	}
}

func TestBroadcastExecutionEndToEnd(t *testing.T) {
	g := NewGraph("broadcast-e2e")
	a, _ := g.AddValue(dtype.Float32, []int64{2, 1})
	b, _ := g.AddValue(dtype.Float32, []int64{3})
	add, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if _, err := g.AddNode(OpOutput, add.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	av, err := tensor.From[float32]([]float32{1, 2}, 2, 1)
	if err != nil {
		t.Fatalf("tensor a: %v", err)
	}
	defer av.Close()
	bv, err := tensor.From[float32]([]float32{10, 20, 30}, 3)
	if err != nil {
		t.Fatalf("tensor b: %v", err)
	}
	defer bv.Close()
	inputs := map[ValueID]any{a.ID: av, b.ID: bv}

	compiled, err := RunCPU(context.Background(), g, inputs)
	if err != nil {
		t.Fatalf("RunCPU: %v", err)
	}
	eager, err := RunEager(context.Background(), g, inputs)
	if err != nil {
		t.Fatalf("RunEager: %v", err)
	}
	assertTensorClose(t, firstOutputTensor(t, compiled), firstOutputTensor(t, eager), 1e-5)
	want, err := tensor.From[float32]([]float32{11, 21, 31, 12, 22, 32}, 2, 3)
	if err != nil {
		t.Fatalf("tensor want: %v", err)
	}
	defer want.Close()
	assertTensorClose(t, firstOutputTensor(t, compiled), want, 1e-5)
}

func TestBroadcastConstantFold(t *testing.T) {
	g := NewGraph("broadcast-fold")
	a, _ := g.AddValue(dtype.Float32, []int64{2, 1})
	b, _ := g.AddValue(dtype.Float32, []int64{3})
	if err := g.SetConstantValue(a.ID, []float64{1, 2}); err != nil {
		t.Fatalf("SetConstantValue a: %v", err)
	}
	if err := g.SetConstantValue(b.ID, []float64{10, 20, 30}); err != nil {
		t.Fatalf("SetConstantValue b: %v", err)
	}
	n, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	_ = n
	if err := ConstantFold(g); err != nil {
		t.Fatalf("ConstantFold: %v", err)
	}
	want := []float64{11, 21, 31, 12, 22, 32}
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
		if match {
			found = true
		}
	}
	if !found {
		t.Fatalf("broadcast constant fold result %v not found", want)
	}
}

func TestLayoutFieldValidation(t *testing.T) {
	g := NewGraph("layout-field")
	v, _ := g.AddValue(dtype.Float32, []int64{2})
	if v.EffectiveLayout() != tensor.LayoutContiguous {
		t.Fatalf("default layout = %v, want contiguous", v.EffectiveLayout())
	}
	if err := g.Validate(); err != nil {
		t.Fatalf("Validate default layout: %v", err)
	}
	v.Layout = tensor.LayoutStrided
	if err := g.Validate(); !errors.Is(err, errs.ErrInvalidLayout) {
		t.Fatalf("strided layout error = %v, want ErrInvalidLayout", err)
	}
	v.Layout = tensor.Layout(99)
	if err := g.Validate(); !errors.Is(err, errs.ErrInvalidLayout) {
		t.Fatalf("invalid layout error = %v, want ErrInvalidLayout", err)
	}
	v.Layout = tensor.LayoutInvalid
	if err := g.Validate(); err != nil {
		t.Fatalf("zero layout should be treated as contiguous contract: %v", err)
	}
	if v.EffectiveLayout() != tensor.LayoutContiguous {
		t.Fatalf("zero layout effective = %v, want contiguous", v.EffectiveLayout())
	}
}

func TestLayoutPreservedByCloneAndFingerprint(t *testing.T) {
	build := func(layout tensor.Layout) *Graph {
		g := NewGraph("layout-fp")
		a, _ := g.AddValue(dtype.Float32, []int64{2})
		a.Layout = layout
		b, _ := g.AddValue(dtype.Float32, []int64{2})
		n, _ := g.AddNode(OpAdd, a, b)
		_, _ = g.AddNode(OpOutput, n.Outputs[0])
		return g
	}
	contiguous := build(tensor.LayoutContiguous)
	zero := build(tensor.LayoutInvalid)
	fpC, err := contiguous.Fingerprint()
	if err != nil {
		t.Fatalf("Fingerprint contiguous: %v", err)
	}
	fpZ, err := zero.Fingerprint()
	if err != nil {
		t.Fatalf("Fingerprint zero layout: %v", err)
	}
	if fpC != fpZ {
		t.Fatal("zero layout and contiguous layout must fingerprint identically (effective layout)")
	}
	strided := build(tensor.LayoutStrided)
	if _, err := strided.Fingerprint(); err == nil {
		t.Fatal("strided layout graph should fail fingerprint validation")
	}
	clone, err := strided.Clone()
	if err != nil {
		t.Fatalf("Clone: %v", err)
	}
	cv, ok := clone.Value(strided.Values()[0].ID)
	if !ok || cv.Layout != tensor.LayoutStrided {
		t.Fatalf("clone layout = %v ok=%v, want strided preserved", cv, ok)
	}
}

func TestInferenceCoverageAllRegisteredOps(t *testing.T) {
	t.Run("mul_broadcast_positive", func(t *testing.T) {
		g := NewGraph("cov-mul")
		a, _ := g.AddValue(dtype.Float64, []int64{3, 1})
		b, _ := g.AddValue(dtype.Float64, []int64{3})
		n, _ := g.AddNode(OpMul, a, b)
		res, err := InferNodeOutput(n)
		if err != nil {
			t.Fatalf("InferNodeOutput mul: %v", err)
		}
		if !equalInt64s(res.Shape, []int64{3, 3}) || res.DType != dtype.Float64 {
			t.Fatalf("mul inference = %v %v, want [3 3] float64", res.Shape, res.DType)
		}
	})
	t.Run("relu_positive_and_unknown_dtype", func(t *testing.T) {
		g := NewGraph("cov-relu")
		a, _ := g.AddValue(dtype.Float32, []int64{4})
		n, _ := g.AddNode(OpRelu, a)
		res, err := InferNodeOutput(n)
		if err != nil || !equalInt64s(res.Shape, []int64{4}) {
			t.Fatalf("relu inference = %v err=%v, want [4]", res, err)
		}
		unknown := g.addValueUnchecked(dtype.Invalid, []int64{4})
		n2, _ := g.AddNode(OpRelu, unknown)
		if _, err := InferNodeOutput(n2); err == nil {
			t.Fatal("relu with unknown input dtype should fail inference")
		}
	})
	t.Run("output_positive_and_unknown_shape", func(t *testing.T) {
		g := NewGraph("cov-output")
		a, _ := g.AddValue(dtype.Float32, []int64{2, 2})
		n, _ := g.AddNode(OpOutput, a)
		res, err := InferNodeOutput(n)
		if err != nil || !equalInt64s(res.Shape, []int64{2, 2}) {
			t.Fatalf("output inference = %v err=%v, want [2 2]", res, err)
		}
		unknown := g.addValueUnchecked(dtype.Float32, nil)
		n2, _ := g.AddNode(OpOutput, unknown)
		if _, err := InferNodeOutput(n2); err == nil {
			t.Fatal("output with unknown input shape should fail inference")
		}
	})
	t.Run("placeholder_and_constant_require_preset_metadata", func(t *testing.T) {
		g := NewGraph("cov-markers")
		p, _ := g.AddNode(OpPlaceholder)
		if _, err := InferNodeOutput(p); err == nil {
			t.Fatal("placeholder without preset metadata should fail")
		}
		p.Outputs[0].DType = dtype.Float32
		p.Outputs[0].Shape = []int64{5}
		res, err := InferNodeOutput(p)
		if err != nil || !equalInt64s(res.Shape, []int64{5}) {
			t.Fatalf("placeholder inference = %v err=%v, want [5]", res, err)
		}
		c, _ := g.AddNode(OpConstant)
		if _, err := InferNodeOutput(c); err == nil {
			t.Fatal("constant without preset metadata should fail")
		}
		c.Outputs[0].DType = dtype.Float64
		c.Outputs[0].Shape = []int64{1}
		if _, err := InferNodeOutput(c); err != nil {
			t.Fatalf("constant inference: %v", err)
		}
	})
	t.Run("fused_elementwise_and_activation_broadcast", func(t *testing.T) {
		g := NewGraph("cov-fused-elem")
		a, _ := g.AddValue(dtype.Float32, []int64{2, 1})
		b, _ := g.AddValue(dtype.Float32, []int64{3})
		c, _ := g.AddValue(dtype.Float32, []int64{2, 3})
		for _, tc := range []struct {
			op   OpType
			ins  []*Value
			want []int64
		}{
			{OpType(FusedAddRelu), []*Value{a, b}, []int64{2, 3}},
			{OpType(FusedAddAdd), []*Value{a, b, c}, []int64{2, 3}},
			{OpType(FusedMulAdd), []*Value{a, b, c}, []int64{2, 3}},
			{OpType(FusedMulMul), []*Value{a, b, c}, []int64{2, 3}},
			{OpType(FusedElementwiseChain), []*Value{a, b, c}, []int64{2, 3}},
		} {
			n, err := g.AddNode(tc.op, tc.ins...)
			if err != nil {
				t.Fatalf("AddNode %s: %v", tc.op, err)
			}
			res, err := InferNodeOutput(n)
			if err != nil {
				t.Fatalf("InferNodeOutput %s: %v", tc.op, err)
			}
			if !equalInt64s(res.Shape, tc.want) {
				t.Fatalf("%s inference = %v, want %v", tc.op, res.Shape, tc.want)
			}
		}
	})
	t.Run("fused_matmul_relu_and_rank_rejection", func(t *testing.T) {
		g := NewGraph("cov-fused-mm")
		a, _ := g.AddValue(dtype.Float32, []int64{2, 3})
		b, _ := g.AddValue(dtype.Float32, []int64{3, 4})
		n, _ := g.AddNode(OpType(FusedMatMulRelu), a, b)
		res, err := InferNodeOutput(n)
		if err != nil || !equalInt64s(res.Shape, []int64{2, 4}) {
			t.Fatalf("fused matmul inference = %v err=%v, want [2 4]", res, err)
		}
		rank3, _ := g.AddValue(dtype.Float32, []int64{2, 3, 4})
		n2, _ := g.AddNode(OpMatMul, rank3, b)
		if _, err := InferNodeOutput(n2); err == nil {
			t.Fatal("rank-3 matmul should fail inference (batched matmul not in compute contract)")
		}
	})
}
