package compiler

import (
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func TestPassDiagnosticsAreDataSafe(t *testing.T) {
	g := NewGraph("diag")
	a, _ := g.AddValue(dtype.Float32, []int64{4})
	b, _ := g.AddValue(dtype.Float32, []int64{4})
	n, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	n.Outputs[0].DType = dtype.Float32
	if _, err := g.AddNode(OpOutput, n.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := g.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}

	diags := []PassDiagnostic{}
	d, err := RunConstantFold(g)
	if err != nil {
		t.Fatalf("RunConstantFold: %v", err)
	}
	diags = append(diags, d)
	d, err = RunEliminateDeadCode(g)
	if err != nil {
		t.Fatalf("RunEliminateDeadCode: %v", err)
	}
	diags = append(diags, d)
	d, err = RunFusion(g)
	if err != nil {
		t.Fatalf("RunFusion: %v", err)
	}
	diags = append(diags, d)

	for _, diag := range diags {
		if diag.Pass == "" || diag.Reason == "" {
			t.Fatalf("incomplete diagnostic: %+v", diag)
		}
		lower := strings.ToLower(diag.Reason + " " + diag.Pass)
		for _, bad := range []string{"secret", "token", "password", "tensor(", "[]float", "[]byte{"} {
			if strings.Contains(lower, bad) {
				t.Fatalf("unsafe diagnostic: %+v", diag)
			}
		}
	}
}
