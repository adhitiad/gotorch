package compiler

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestValueKindClassification(t *testing.T) {
	g := NewGraph("kinds")
	in, _ := g.AddValue(dtype.Float32, []int64{2})
	param, _ := g.AddValue(dtype.Float32, []int64{2})
	if err := g.MarkParameter(param.ID, true); err != nil {
		t.Fatalf("MarkParameter: %v", err)
	}
	c := g.addValueUnchecked(dtype.Float32, []int64{2})
	cNode := &Node{ID: g.nextNodeID, Op: OpConstant, Outputs: []*Value{c}, Attrs: map[string]any{}}
	g.nextNodeID++
	c.From = cNode
	g.nodes[cNode.ID] = cNode
	g.nodeOrder = append(g.nodeOrder, cNode.ID)
	if err := g.SetConstantValue(c.ID, []float64{1, 2}); err != nil {
		t.Fatalf("SetConstantValue: %v", err)
	}

	add, err := g.AddNode(OpAdd, in, param)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	relu, err := g.AddNode(OpRelu, add.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode relu: %v", err)
	}
	out, err := g.AddNode(OpOutput, relu.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode output: %v", err)
	}

	cases := []struct {
		id   ValueID
		want ValueKind
	}{
		{in.ID, ValueKindInput},
		{param.ID, ValueKindParameter},
		{c.ID, ValueKindConstant},
		{add.Outputs[0].ID, ValueKindTemporary},
		{relu.Outputs[0].ID, ValueKindOutput},
		{out.Outputs[0].ID, ValueKindOutput},
	}
	for _, tc := range cases {
		got, err := g.ValueKind(tc.id)
		if err != nil {
			t.Fatalf("ValueKind(%d): %v", tc.id, err)
		}
		if got != tc.want {
			t.Fatalf("ValueKind(%d) = %s, want %s", tc.id, got, tc.want)
		}
	}

	if err := g.MarkMutableState(add.Outputs[0].ID, true); err != nil {
		t.Fatalf("MarkMutableState: %v", err)
	}
	if got, _ := g.ValueKind(add.Outputs[0].ID); got != ValueKindMutableState {
		t.Fatalf("mutable kind = %s, want mutable-state", got)
	}

	relu.Attrs[AttrSideEffect] = true
	if got, _ := g.ValueKind(relu.Outputs[0].ID); got != ValueKindMutableState {
		t.Fatalf("side-effect kind = %s, want mutable-state", got)
	}
}

func TestValueKindMarksSurviveClone(t *testing.T) {
	g := NewGraph("clone-marks")
	in, _ := g.AddValue(dtype.Float32, []int64{2})
	if err := g.MarkParameter(in.ID, true); err != nil {
		t.Fatalf("MarkParameter: %v", err)
	}
	if err := g.MarkMutableState(in.ID, true); err != nil {
		t.Fatalf("MarkMutableState: %v", err)
	}
	clone, err := g.Clone()
	if err != nil {
		t.Fatalf("Clone: %v", err)
	}
	if !clone.IsParameter(in.ID) || !clone.IsMutableState(in.ID) {
		t.Fatal("clone lost value marks")
	}
	if err := clone.MarkParameter(in.ID, false); err != nil {
		t.Fatalf("MarkParameter(false): %v", err)
	}
	if g.IsParameter(in.ID) != true {
		t.Fatal("unmarking clone mutated the original graph")
	}
}

func TestMarkParameterRejectsProducedValue(t *testing.T) {
	g := NewGraph("param-produced")
	in, _ := g.AddValue(dtype.Float32, []int64{2})
	n, _ := g.AddNode(OpRelu, in)
	if err := g.MarkParameter(n.Outputs[0].ID, true); err == nil {
		t.Fatal("expected parameter mark on produced value to fail")
	} else if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("error = %v, want ErrInvalidArgument", err)
	}
}

func TestValueMarksRejectUnknownValue(t *testing.T) {
	g := NewGraph("marks-unknown")
	if err := g.MarkParameter(ValueID(999), true); !errors.Is(err, errs.ErrValueNotFound) {
		t.Fatalf("MarkParameter error = %v, want ErrValueNotFound", err)
	}
	if err := g.MarkMutableState(ValueID(999), true); !errors.Is(err, errs.ErrValueNotFound) {
		t.Fatalf("MarkMutableState error = %v, want ErrValueNotFound", err)
	}
}

func TestValidateRejectsStaleValueMark(t *testing.T) {
	g := NewGraph("stale-mark")
	in, _ := g.AddValue(dtype.Float32, []int64{2})
	if err := g.MarkParameter(in.ID, true); err != nil {
		t.Fatalf("MarkParameter: %v", err)
	}
	delete(g.values, in.ID)
	g.valueOrder = nil
	if err := g.Validate(); !errors.Is(err, errs.ErrInvalidGraph) {
		t.Fatalf("Validate error = %v, want ErrInvalidGraph", err)
	}
}

func TestOutputValueIDs(t *testing.T) {
	g := NewGraph("outputs")
	in, _ := g.AddValue(dtype.Float32, []int64{2})
	n, _ := g.AddNode(OpRelu, in)
	o, _ := g.AddNode(OpOutput, n.Outputs[0])
	ids := g.OutputValueIDs()
	if len(ids) != 1 || ids[0] != n.Outputs[0].ID {
		t.Fatalf("OutputValueIDs = %v, want [%d]", ids, n.Outputs[0].ID)
	}
	_ = o
}

func TestValidateRejectsDuplicateOutputMarker(t *testing.T) {
	g := NewGraph("duplicate-output")
	in, _ := g.AddValue(dtype.Float32, []int64{2})
	n, _ := g.AddNode(OpRelu, in)
	if _, err := g.AddNode(OpOutput, n.Outputs[0]); err != nil {
		t.Fatalf("first output: %v", err)
	}
	if _, err := g.AddNode(OpOutput, n.Outputs[0]); err != nil {
		t.Fatalf("second output: %v", err)
	}
	if err := g.Validate(); !errors.Is(err, errs.ErrInvalidGraph) {
		t.Fatalf("Validate error = %v, want ErrInvalidGraph", err)
	}
}

func TestValidateRejectsConsumedOutputResult(t *testing.T) {
	g := NewGraph("consumed-output")
	in, _ := g.AddValue(dtype.Float32, []int64{2})
	n, _ := g.AddNode(OpRelu, in)
	o, _ := g.AddNode(OpOutput, n.Outputs[0])
	if _, err := g.AddNode(OpRelu, o.Outputs[0]); err != nil {
		t.Fatalf("consume output: %v", err)
	}
	if err := g.Validate(); !errors.Is(err, errs.ErrInvalidGraph) {
		t.Fatalf("Validate error = %v, want ErrInvalidGraph", err)
	}
}

func TestValidateRejectsDuplicateNodeOutput(t *testing.T) {
	g := NewGraph("duplicate-node-output")
	in, _ := g.AddValue(dtype.Float32, []int64{2})
	n, _ := g.AddNode(OpRelu, in)
	n.Outputs = append(n.Outputs, n.Outputs[0])
	if err := g.Validate(); !errors.Is(err, errs.ErrInvalidGraph) {
		t.Fatalf("Validate error = %v, want ErrInvalidGraph", err)
	}
}
