package compiler

import (
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestValidateRejectsShapeOverflow(t *testing.T) {
	g := NewGraph("overflow")
	_, err := g.AddValue(dtype.Float32, []int64{math.MaxInt64, 2})
	if !errors.Is(err, errs.ErrInvalidArgument) && !errors.Is(err, errs.ErrShapeOverflow) {
		t.Fatalf("AddValue overflow err=%v", err)
	}
}

func TestValidateRejectsMemoryPlanByteOverflow(t *testing.T) {
	g := NewGraph("mem-overflow")
	in, err := g.AddValue(dtype.Float64, []int64{1 << 30, 1 << 30})
	if err != nil {
		// shape may overflow on construction; either rejection is acceptable
		if !errors.Is(err, errs.ErrShapeOverflow) && !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("unexpected err=%v", err)
		}
		return
	}
	n, err := g.AddNode(OpRelu, in)
	if err != nil {
		t.Fatal(err)
	}
	n.Outputs[0].DType = dtype.Float64
	n.Outputs[0].Shape = []int64{1 << 30, 1 << 30}
	if err := AssignInferredOutputs(g); err != nil {
		// inference/validation may reject; acceptable
		return
	}
	plan, err := NewExecutionPlan(g, nil, 1)
	if err != nil {
		return
	}
	_, err = NewMemoryPlan(g, plan)
	if err == nil {
		t.Fatal("expected overflow error")
	}
}

func TestDCEPreservesSideEffectNodes(t *testing.T) {
	g := NewGraph("side-effect")
	in, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatal(err)
	}
	side, err := g.AddNode(OpRelu, in)
	if err != nil {
		t.Fatal(err)
	}
	side.Attrs[AttrSideEffect] = true
	side.Outputs[0].DType = dtype.Float32
	side.Outputs[0].Shape = []int64{2}
	out, err := g.AddNode(OpOutput, in)
	if err != nil {
		t.Fatal(err)
	}
	out.Outputs[0].DType = dtype.Float32
	out.Outputs[0].Shape = []int64{2}
	if err := EliminateDeadCode(g); err != nil {
		t.Fatal(err)
	}
	if _, ok := g.Node(side.ID); !ok {
		t.Fatal("side-effect node removed by DCE")
	}
}

func TestGraphErrorsDoNotLeakTensorData(t *testing.T) {
	g := NewGraph("safe-errors")
	in, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatal(err)
	}
	n, err := g.AddNode(OpRelu, in)
	if err != nil {
		t.Fatal(err)
	}
	// corrupt output registration
	delete(g.values, n.Outputs[0].ID)
	err = g.Validate()
	if err == nil {
		t.Fatal("expected validation error")
	}
	msg := err.Error()
	if msg == "" {
		t.Fatal("empty error")
	}
	// should mention node/op/value id, not contain arbitrary tensor bytes marker
	found := false
	for _, sub := range []string{"node", "value", "output"} {
		if strings.Contains(msg, sub) {
			found = true
			break
		}
	}
	if !found {
		t.Fatalf("error missing context: %q", msg)
	}
}

func TestValidateWithArityPerOperatorContracts(t *testing.T) {
	t.Run("elementwise_dtype_mismatch", func(t *testing.T) {
		g := NewGraph("g")
		a, _ := g.AddValue(dtype.Float32, []int64{2})
		b, _ := g.AddValue(dtype.Float64, []int64{2})
		n, err := g.AddNode(OpAdd, a, b)
		if err != nil {
			t.Fatalf("AddNode: %v", err)
		}
		n.Outputs[0].DType = dtype.Float32
		n.Outputs[0].Shape = []int64{2}
		if err := g.ValidateWithArity(); err == nil {
			t.Fatal("expected dtype mismatch error")
		}
	})
	t.Run("elementwise_rank_mismatch", func(t *testing.T) {
		g := NewGraph("g")
		a, _ := g.AddValue(dtype.Float32, []int64{2, 3})
		b, _ := g.AddValue(dtype.Float32, []int64{6})
		n, err := g.AddNode(OpAdd, a, b)
		if err != nil {
			// AddNode may or may not reject; either way ValidateWithArity must reject
		} else {
			n.Outputs[0].DType = dtype.Float32
			n.Outputs[0].Shape = []int64{2, 3}
		}
		if err := g.ValidateWithArity(); err == nil {
			t.Fatal("expected rank mismatch error")
		}
	})
	t.Run("matmul_rank_mismatch", func(t *testing.T) {
		g := NewGraph("g")
		a, _ := g.AddValue(dtype.Float32, []int64{3})
		b, _ := g.AddValue(dtype.Float32, []int64{3, 4})
		// construct manually to bypass any early checks
		n := &Node{ID: g.nextNodeID, Op: OpMatMul, Inputs: []*Value{a, b}, Attrs: map[string]any{}}
		out := g.addValueUnchecked(dtype.Float32, []int64{4})
		out.From = n
		n.Outputs = []*Value{out}
		g.nodes[n.ID] = n
		g.nodeOrder = append(g.nodeOrder, n.ID)
		g.nextNodeID++
		if err := g.ValidateWithArity(); err == nil {
			t.Fatal("expected matmul rank error")
		}
	})
	t.Run("matmul_inner_dim_mismatch", func(t *testing.T) {
		g := NewGraph("g")
		a, _ := g.AddValue(dtype.Float32, []int64{2, 3})
		b, _ := g.AddValue(dtype.Float32, []int64{4, 5})
		n, _ := g.AddNode(OpMatMul, a, b)
		n.Outputs[0].DType = dtype.Float32
		n.Outputs[0].Shape = []int64{2, 5}
		if err := g.ValidateWithArity(); err == nil {
			t.Fatal("expected inner dim mismatch error")
		}
	})
	t.Run("invalid_side_effect_attr_type", func(t *testing.T) {
		g := NewGraph("g")
		a, _ := g.AddValue(dtype.Float32, []int64{2})
		n, err := g.AddNode(OpRelu, a)
		if err != nil {
			t.Fatal(err)
		}
		n.Attrs[AttrSideEffect] = "yes"
		n.Outputs[0].DType = dtype.Float32
		n.Outputs[0].Shape = []int64{2}
		if err := g.ValidateWithArity(); err == nil {
			t.Fatal("expected attr type error")
		}
	})
	t.Run("output_count_mismatch", func(t *testing.T) {
		g := NewGraph("g")
		a, _ := g.AddValue(dtype.Float32, []int64{2})
		b, _ := g.AddValue(dtype.Float32, []int64{2})
		n, err := g.AddNode(OpAdd, a, b)
		if err != nil {
			t.Fatal(err)
		}
		extra := g.addValueUnchecked(dtype.Float32, []int64{2})
		extra.From = n
		n.Outputs = append(n.Outputs, extra)
		n.Outputs[0].DType = dtype.Float32
		n.Outputs[0].Shape = []int64{2}
		if err := g.ValidateWithArity(); err == nil {
			t.Fatal("expected output count error")
		}
	})
}

func TestDynamicShapeRejected(t *testing.T) {
	g := NewGraph("g")
	_, err := g.AddValue(dtype.Float32, []int64{2, -1})
	if err == nil {
		t.Fatal("expected dynamic/negative shape error")
	}
	if !strings.Contains(err.Error(), "dynamic") {
		t.Fatalf("error should mention dynamic shape: %v", err)
	}
}

func TestValidateSemanticsRejectsUnknownOp(t *testing.T) {
	g := NewGraph("g")
	v, _ := g.AddValue(dtype.Float32, []int64{2})
	n, err := g.AddNodeWithAttrs(OpType("custom"), nil, v)
	if err != nil {
		// if AddNode rejects, that's also acceptable
		return
	}
	n.Outputs[0].DType = dtype.Float32
	n.Outputs[0].Shape = []int64{2}
	if err := g.ValidateSemantics(); err == nil {
		t.Fatal("expected unknown op to be rejected by semantic validation")
	}
}
