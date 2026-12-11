package compiler_test

import (
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/platform"
)

func TestPlacementFallbackRequired(t *testing.T) {
	g := compiler.NewGraph("test")
	left, err := g.AddValue(dtype.Float32, []int64{2, 3})
	if err != nil {
		t.Fatalf("AddValue left: %v", err)
	}
	right, err := g.AddValue(dtype.Float32, []int64{2, 3})
	if err != nil {
		t.Fatalf("AddValue right: %v", err)
	}
	addNode, err := g.AddNode(compiler.OpAdd, left, right)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	addNode.Outputs[0].DType = dtype.Float32
	if err := g.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}

	policy := compiler.PlacementPolicy{Fallback: compiler.PlacementFallbackRequired}
	_, err = compiler.Place(g, nil, nil, &policy)
	if err == nil {
		t.Fatal("expected error when fallback is required but not granted")
	}
}

func TestPlacementReferenceCoverageNotPhysicalAccelerator(t *testing.T) {
	g := compiler.NewGraph("test")
	left, err := g.AddValue(dtype.Float32, []int64{2, 3})
	if err != nil {
		t.Fatalf("AddValue left: %v", err)
	}
	right, err := g.AddValue(dtype.Float32, []int64{2, 3})
	if err != nil {
		t.Fatalf("AddValue right: %v", err)
	}
	addNode, err := g.AddNode(compiler.OpAdd, left, right)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	addNode.Outputs[0].DType = dtype.Float32
	if err := g.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}

	coverage := accelerator.NewCoverageMatrix()
	if err := coverage.Declare(accelerator.CoverageEntry{
		Operator:  "add",
		DType:     dtype.Float32,
		Status:    accelerator.CoverageReference,
		Tolerance: accelerator.Tolerance{Absolute: 1e-5, Relative: 1e-5},
	}); err != nil {
		t.Fatalf("Declare: %v", err)
	}

	reg := accelerator.AdapterRegistration{
		Name:         "test-ref",
		BuildTag:     accelerator.AdapterBuildTag("gotorch_test"),
		Kind:         accelerator.AdapterKindTPU,
		Targets:      []platform.Target{{OS: "linux", Arch: "amd64"}},
		Provider:     nil,
		Capabilities: 0,
		Coverage:     coverage,
	}
	adapters := []accelerator.AdapterRegistration{reg}
	adapterDevices := map[string][]accelerator.Device{
		"test-ref": {{Kind: accelerator.DeviceKindTPU, ID: "tpu:0"}},
	}

	policy := compiler.DefaultPlacementPolicy()
	placement, err := compiler.Place(g, adapters, adapterDevices, &policy)
	if err != nil {
		t.Fatalf("Place: %v", err)
	}

	d, ok := placement.Decision(addNode.ID)
	if !ok {
		t.Fatal("no decision for add node")
	}
	if d.Backend != compiler.PlacementBackendCPU {
		t.Fatalf("add node backend = %v, want CPU (reference is not physical accelerator)", d.Backend)
	}
}

func TestPlacementDispatchDiagnostics(t *testing.T) {
	g := compiler.NewGraph("test")
	left, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatalf("AddValue left: %v", err)
	}
	right, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatalf("AddValue right: %v", err)
	}
	addNode, err := g.AddNode(compiler.OpAdd, left, right)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	addNode.Outputs[0].DType = dtype.Float32
	addNode.Outputs[0].Shape = []int64{2}
	if err := g.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}

	policy := compiler.DefaultPlacementPolicy()
	placement, err := compiler.Place(g, nil, nil, &policy)
	if err != nil {
		t.Fatalf("Place: %v", err)
	}

	diags := placement.Diagnostics()
	if len(diags) == 0 {
		t.Fatal("expected dispatch diagnostics")
	}
	for _, diag := range diags {
		if diag.Op != compiler.OpAdd && diag.Op != compiler.OpOutput {
			t.Fatalf("unexpected op in diagnostic: %v", diag.Op)
		}
		if diag.Reason == "" {
			t.Fatal("diagnostic reason should not be empty")
		}
	}
	// CPU fallback diagnostic should have Fallback=true.
	cpuDiag := diags[0]
	if !cpuDiag.Fallback {
		t.Fatal("CPU fallback diagnostic should have Fallback=true")
	}
}
