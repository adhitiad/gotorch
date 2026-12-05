package compiler

import (
	"errors"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestRegisteredSchemasAreTypedAndDeterministic(t *testing.T) {
	for _, op := range RegisteredOps() {
		schema, ok := LookupOpSchema(op)
		if !ok {
			t.Fatalf("registered op %q has no schema", op)
		}
		if !schema.Deterministic {
			t.Fatalf("op %q is not marked deterministic", op)
		}
		for name, declared := range schema.Attrs {
			if !schemaAttrTypeSupported(declared) {
				t.Fatalf("op %q attr %q declares unsupported type %q", op, name, declared)
			}
		}
	}
}

func TestSchemaRejectsUnsupportedDType(t *testing.T) {
	g := NewGraph("dtype-unsupported")
	a, _ := g.AddValue(dtype.Bool, []int64{2})
	b, _ := g.AddValue(dtype.Bool, []int64{2})
	if _, err := g.AddNode(OpAdd, a, b); err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if err := g.ValidateWithArity(); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("ValidateWithArity error = %v, want ErrUnsupportedDType", err)
	}
}

func TestSchemaRejectsMismatchedInputDType(t *testing.T) {
	g := NewGraph("dtype-mismatch")
	a, _ := g.AddValue(dtype.Float32, []int64{2})
	b, _ := g.AddValue(dtype.Int32, []int64{2})
	if _, err := g.AddNode(OpAdd, a, b); err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if err := g.ValidateWithArity(); err == nil {
		t.Fatal("expected dtype mismatch error")
	}
}

func TestSchemaRejectsOutputDTypeMismatch(t *testing.T) {
	g := NewGraph("output-dtype")
	in, _ := g.AddValue(dtype.Float32, []int64{2})
	n, _ := g.AddNode(OpRelu, in)
	n.Outputs[0].DType = dtype.Int32
	n.Outputs[0].Shape = []int64{2}
	if err := g.ValidateWithArity(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("ValidateWithArity error = %v, want ErrInvalidArgument", err)
	}
}

func TestSchemaRejectsWrongFusedOpsType(t *testing.T) {
	g := NewGraph("fused-attr")
	a, _ := g.AddValue(dtype.Float32, []int64{2})
	b, _ := g.AddValue(dtype.Float32, []int64{2})
	n, err := g.AddNode(OpType(FusedAddRelu), a, b)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	n.Attrs["fused_ops"] = "not-ops"
	if err := g.ValidateWithArity(); err == nil {
		t.Fatal("expected fused_ops type error")
	}
}

func TestSchemaRejectsFusedOpsWithUnregisteredOp(t *testing.T) {
	g := NewGraph("fused-unregistered")
	a, _ := g.AddValue(dtype.Float32, []int64{2})
	b, _ := g.AddValue(dtype.Float32, []int64{2})
	n, err := g.AddNode(OpType(FusedAddRelu), a, b)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	n.Attrs["fused_ops"] = []OpType{OpAdd, OpType("not-registered")}
	if err := g.ValidateWithArity(); err == nil {
		t.Fatal("expected unregistered fused op error")
	}
}

func TestSchemaRejectsCompilerAttrOnWrongOp(t *testing.T) {
	g := NewGraph("wrong-attr")
	a, _ := g.AddValue(dtype.Float32, []int64{2})
	b, _ := g.AddValue(dtype.Float32, []int64{2})
	n, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	n.Attrs["fused_ops"] = []OpType{OpAdd, OpRelu}
	if err := g.ValidateWithArity(); err == nil {
		t.Fatal("expected compiler attribute rejection")
	}
}

func TestSchemaAllowsExtensionAttr(t *testing.T) {
	g := NewGraph("extension-attr")
	a, _ := g.AddValue(dtype.Float32, []int64{2})
	b, _ := g.AddValue(dtype.Float32, []int64{2})
	n, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	n.Attrs["name"] = "add-node"
	if err := g.ValidateWithArity(); err != nil {
		t.Fatalf("extension attr should be allowed: %v", err)
	}
}

func TestSchemaConstantValueAttrIsTyped(t *testing.T) {
	g := NewGraph("constant-attr")
	n, err := g.AddNode(OpConstant)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	n.Outputs[0].DType = dtype.Float32
	n.Outputs[0].Shape = []int64{1}
	n.Attrs[constantValueKey] = "payload"
	if err := g.ValidateWithArity(); err == nil {
		t.Fatal("expected constant value attr type error")
	}
	n.Attrs[constantValueKey] = []float64{1}
	if err := g.ValidateWithArity(); err != nil {
		t.Fatalf("valid constant attr rejected: %v", err)
	}
}

func TestOutputOpMarksAliasedOutput(t *testing.T) {
	g := NewGraph("alias-output")
	in, _ := g.AddValue(dtype.Float32, []int64{2})
	n, _ := g.AddNode(OpRelu, in)
	o, err := g.AddNode(OpOutput, n.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if !o.Outputs[0].AliasConstraint {
		t.Fatal("output op result must be alias-constrained")
	}
	if err := g.ValidateWithArity(); err != nil {
		t.Fatalf("ValidateWithArity: %v", err)
	}
	o.Outputs[0].AliasConstraint = false
	if err := g.ValidateWithArity(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("ValidateWithArity error = %v, want ErrInvalidArgument", err)
	}
}

func TestSchemaErrorDoesNotLeakAttrValue(t *testing.T) {
	g := NewGraph("attr-secret")
	a, _ := g.AddValue(dtype.Float32, []int64{2})
	n, _ := g.AddNode(OpRelu, a)
	n.Attrs[AttrSideEffect] = "super-secret-value"
	err := g.ValidateWithArity()
	if err == nil {
		t.Fatal("expected attr type error")
	}
	if strings.Contains(err.Error(), "super-secret-value") {
		t.Fatalf("error leaked attribute value: %v", err)
	}
}
