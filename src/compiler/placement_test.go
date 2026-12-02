package compiler_test

import (
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/platform"
)

func TestGraphPlacementAddAndOutputFallbackCPU(t *testing.T) {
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
	outNode, err := g.AddNode(compiler.OpOutput, addNode.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := g.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}

	reg := accelerator.AdapterRegistration{
		Name:         "test-tpu",
		BuildTag:     accelerator.AdapterBuildTag("gotorch_tpu"),
		Kind:         accelerator.AdapterKindTPU,
		Targets:      []platform.Target{{OS: "linux", Arch: "amd64"}},
		Provider:     nil,
		Capabilities: 0,
	}
	adapters := []accelerator.AdapterRegistration{reg}
	adapterDevices := map[string][]accelerator.Device{}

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
		t.Fatalf("add node backend = %v, want CPU", d.Backend)
	}
	if d.Reason == "" {
		t.Fatal("add node reason should not be empty")
	}

	d, ok = placement.Decision(outNode.ID)
	if !ok {
		t.Fatal("no decision for output node")
	}
	if d.Backend != compiler.PlacementBackendCPU {
		t.Fatalf("output node backend = %v, want CPU", d.Backend)
	}
}

func TestGraphPlacementAdapterSupportsOperation(t *testing.T) {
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

	// Adapter with coverage declaring add/float32 at experimental
	coverage := accelerator.NewCoverageMatrix()
	if err := coverage.Declare(accelerator.CoverageEntry{
		Operator:  "add",
		DType:     dtype.Float32,
		Status:    accelerator.CoverageExperimental,
		Tolerance: accelerator.Tolerance{Absolute: 1e-5, Relative: 1e-5},
	}); err != nil {
		t.Fatalf("Declare: %v", err)
	}

	reg := accelerator.AdapterRegistration{
		Name:         "test-tpu",
		BuildTag:     accelerator.AdapterBuildTag("gotorch_tpu"),
		Kind:         accelerator.AdapterKindTPU,
		Targets:      []platform.Target{{OS: "linux", Arch: "amd64"}},
		Provider:     nil,
		Capabilities: 0,
		Coverage:     coverage,
	}
	adapters := []accelerator.AdapterRegistration{reg}
	adapterDevices := map[string][]accelerator.Device{
		"test-tpu": {{Kind: accelerator.DeviceKindTPU, ID: "tpu:0"}},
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
	if d.Backend != compiler.PlacementBackendAdapter {
		t.Fatalf("add node backend = %v, want Adapter", d.Backend)
	}
	if d.Adapter != "test-tpu" {
		t.Fatalf("add node adapter = %q, want test-tpu", d.Adapter)
	}
	if d.Device.Kind != accelerator.DeviceKindTPU || d.Device.ID != "tpu:0" {
		t.Fatalf("add node device = %+v, want tpu:0", d.Device)
	}
}

func TestGraphPlacementNoDeviceFallsBackCPU(t *testing.T) {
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
		Status:    accelerator.CoverageExperimental,
		Tolerance: accelerator.Tolerance{Absolute: 1e-5, Relative: 1e-5},
	}); err != nil {
		t.Fatalf("Declare: %v", err)
	}

	reg := accelerator.AdapterRegistration{
		Name:         "test-tpu",
		BuildTag:     accelerator.AdapterBuildTag("gotorch_tpu"),
		Kind:         accelerator.AdapterKindTPU,
		Targets:      []platform.Target{{OS: "linux", Arch: "amd64"}},
		Provider:     nil,
		Capabilities: 0,
		Coverage:     coverage,
	}
	adapters := []accelerator.AdapterRegistration{reg}
	// No devices listed for this adapter
	adapterDevices := map[string][]accelerator.Device{}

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
		t.Fatalf("add node backend = %v, want CPU (no device)", d.Backend)
	}
}

func TestGraphPlacementDecisionsAndIndex(t *testing.T) {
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
	mulNode, err := g.AddNode(compiler.OpMul, left, right)
	if err != nil {
		t.Fatalf("AddNode mul: %v", err)
	}
	if err := g.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}

	placement := compiler.NewGraphPlacement()
	d1 := compiler.PlacementDecision{
		NodeID:  addNode.ID,
		Op:      compiler.OpAdd,
		DType:   dtype.Float32,
		Backend: compiler.PlacementBackendCPU,
		Device:  accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"},
		Reason:  "cpu fallback",
	}
	d2 := compiler.PlacementDecision{
		NodeID:  mulNode.ID,
		Op:      compiler.OpMul,
		DType:   dtype.Float32,
		Backend: compiler.PlacementBackendAdapter,
		Adapter: "test-npu",
		Device:  accelerator.Device{Kind: accelerator.DeviceKindNPU, ID: "npu:0"},
		Reason:  "npu supports mul",
	}
	placement.Add(d1)
	placement.Add(d2)

	decisions := placement.Decisions()
	if len(decisions) != 2 {
		t.Fatalf("expected 2 decisions, got %d", len(decisions))
	}

	d, ok := placement.Decision(addNode.ID)
	if !ok || d.Reason != "cpu fallback" {
		t.Fatalf("add decision missing or wrong: %+v", d)
	}
	d, ok = placement.Decision(mulNode.ID)
	if !ok || d.Adapter != "test-npu" {
		t.Fatalf("mul decision missing or wrong: %+v", d)
	}
	if _, ok := placement.Decision(compiler.NodeID(999)); ok {
		t.Fatal("unexpected decision for unknown node")
	}
}

func TestGraphPlacementValidateRejectsNilGraph(t *testing.T) {
	_, err := compiler.Place(nil, nil, nil, nil)
	if err == nil {
		t.Fatal("expected error for nil graph")
	}
}

func TestGraphPlacementApplyToExecutionPlan(t *testing.T) {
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

	plan, err := compiler.NewExecutionPlan(g, nil, 1)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}

	placement := compiler.NewGraphPlacement()
	d := compiler.PlacementDecision{
		NodeID:  addNode.ID,
		Op:      compiler.OpAdd,
		DType:   dtype.Float32,
		Backend: compiler.PlacementBackendCPU,
		Device:  accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"},
		Reason:  "cpu",
	}
	placement.Add(d)

	if err := placement.ApplyToExecutionPlan(plan); err != nil {
		t.Fatalf("ApplyToExecutionPlan: %v", err)
	}

	steps := plan.Steps()
	if len(steps) != 1 {
		t.Fatalf("expected 1 step, got %d", len(steps))
	}
	if steps[0].Backend != compute.BackendReference {
		t.Fatalf("step backend = %v, want Reference", steps[0].Backend)
	}
	if steps[0].Kernel.DType != dtype.Float32 {
		t.Fatalf("step dtype = %v, want Float32", steps[0].Kernel.DType)
	}
}

func TestPlacementDecisionReasonIsDataSafe(t *testing.T) {
	g := compiler.NewGraph("test")
	a, _ := g.AddValue(dtype.Float32, []int64{4})
	b, _ := g.AddValue(dtype.Float32, []int64{4})
	n, err := g.AddNode(compiler.OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	n.Outputs[0].DType = dtype.Float32
	if err := g.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
	policy := compiler.DefaultPlacementPolicy()
	placement, err := compiler.Place(g, nil, nil, &policy)
	if err != nil {
		t.Fatalf("Place: %v", err)
	}
	for _, d := range placement.Decisions() {
		if d.Reason == "" {
			t.Fatalf("empty reason for node %d", d.NodeID)
		}
		lower := strings.ToLower(d.Reason)
		for _, bad := range []string{"secret", "token", "password", "tensor(", "[]float", "[]byte{"} {
			if strings.Contains(lower, bad) {
				t.Fatalf("unsafe reason: %q", d.Reason)
			}
		}
	}
}

func TestPlacementFallbackNever(t *testing.T) {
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

	policy := compiler.PlacementPolicy{Fallback: compiler.PlacementFallbackNever}
	_, err = compiler.Place(g, nil, nil, &policy)
	if err == nil {
		t.Fatal("expected error when fallback is never allowed and no adapter")
	}
}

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
