package compiler

import "testing"

// TestGraphIRVersionContract memastikan versioning IR terlihat pada graph dan
// terbawa oleh Clone, sehingga cache/diagnostik tidak menebak versi.
func TestGraphIRVersionContract(t *testing.T) {
	g := NewGraph("version")
	if g.IRVersion() != IRVersion {
		t.Fatalf("graph IRVersion = %d, want %d", g.IRVersion(), IRVersion)
	}
	clone, err := g.Clone()
	if err != nil {
		t.Fatalf("Clone: %v", err)
	}
	if clone.IRVersion() != IRVersion {
		t.Fatalf("clone IRVersion = %d, want %d", clone.IRVersion(), IRVersion)
	}
	var nilGraph *Graph
	if nilGraph.IRVersion() != 0 {
		t.Fatalf("nil graph IRVersion = %d, want 0", nilGraph.IRVersion())
	}
}

// TestRegisteredOpSchemaContract memeriksa invarian registry operator yang
// menjadi bagian kontrak graph: arity valid, hook inferensi ada, dan core op
// inti terdaftar.
func TestRegisteredOpSchemaContract(t *testing.T) {
	if IRVersion < 1 {
		t.Fatalf("IRVersion = %d, want >= 1", IRVersion)
	}
	ops := RegisteredOps()
	if len(ops) == 0 {
		t.Fatal("RegisteredOps returned no operators")
	}
	seen := make(map[OpType]bool, len(ops))
	for i, op := range ops {
		if seen[op] {
			t.Fatalf("duplicate registered op %q", op)
		}
		seen[op] = true
		if i > 0 && ops[i-1] > op {
			t.Fatalf("RegisteredOps not sorted: %q before %q", ops[i-1], op)
		}
		schema, ok := LookupOpSchema(op)
		if !ok {
			t.Fatalf("RegisteredOps listed %q but LookupOpSchema failed", op)
		}
		if schema.Op != op {
			t.Fatalf("schema.Op = %q, want %q", schema.Op, op)
		}
		if schema.MinInputs < 0 || schema.MaxInputs < schema.MinInputs {
			t.Fatalf("op %q input arity = %d..%d", op, schema.MinInputs, schema.MaxInputs)
		}
		if schema.MinOutputs < 1 || schema.MaxOutputs < schema.MinOutputs {
			t.Fatalf("op %q output arity = %d..%d", op, schema.MinOutputs, schema.MaxOutputs)
		}
		if schema.Infer == nil {
			t.Fatalf("op %q has no inference hook", op)
		}
	}
	for _, op := range []OpType{OpPlaceholder, OpConstant, OpAdd, OpMul, OpMatMul, OpRelu, OpOutput} {
		if !seen[op] {
			t.Fatalf("core op %q is not registered", op)
		}
	}
	if _, ok := LookupOpSchema(OpType("not-registered")); ok {
		t.Fatal("unknown op unexpectedly registered")
	}
}

// TestLookupOpSchemaReturnsDefensiveCopy memastikan schema publik tidak bisa
// memutasi registry global lewat map Attrs.
func TestLookupOpSchemaReturnsDefensiveCopy(t *testing.T) {
	schema, ok := LookupOpSchema(OpAdd)
	if !ok {
		t.Fatal("OpAdd not registered")
	}
	if schema.Attrs == nil {
		t.Fatal("OpAdd schema has nil Attrs")
	}
	schema.Attrs["injected"] = "bool"
	again, ok := LookupOpSchema(OpAdd)
	if !ok {
		t.Fatal("OpAdd not registered on second lookup")
	}
	if _, exists := again.Attrs["injected"]; exists {
		t.Fatal("LookupOpSchema returned a shared attribute map")
	}
}
