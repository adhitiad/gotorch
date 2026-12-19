package compiler

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestKernelWorkspaceBytesNormBound memaku deklarasikan workspace op norm ke
// batas atas nyata kernel referensi (bug-hunt 2026-12-20: formula lama
// (features+cols)*8 under-declare buffer ternormalisasi per worker pada pola
// fused dan gamma/beta per invokasi, melemahkan gate WithMaxWorkspaceBytes).
func TestKernelWorkspaceBytesNormBound(t *testing.T) {
	x := &Value{Shape: []int64{4, 8}} // rank 2, features 8
	param := &Value{Shape: []int64{8}}
	w := &Value{Shape: []int64{8, 6}}
	fused := OpType(FusedLayerNormMatMul)

	// layer_norm: gamma/beta (2*8) + baris (8) + koordinat (rank 2) = 26.
	if got, want := kernelWorkspaceBytes(OpLayerNorm, []*Value{x, param, param}, []int64{4, 8}), int64((2*8+8+2)*8); got != want {
		t.Fatalf("layer_norm workspace = %d, want %d", got, want)
	}
	// fused_layer_norm_matmul: gamma/beta (2*8) + baris+ternormalisasi
	// (2*8) + akumulator kolom (6) = 38.
	if got, want := kernelWorkspaceBytes(fused, []*Value{x, param, param, w}, []int64{4, 6}), int64((2*8+2*8+6)*8); got != want {
		t.Fatalf("fused workspace = %d, want %d", got, want)
	}
	// Bentuk ekstrem harus jenuh ke MaxInt64 tanpa overflow.
	huge := &Value{Shape: []int64{math.MaxInt64}}
	if got := kernelWorkspaceBytes(OpLayerNorm, []*Value{huge}, nil); got != math.MaxInt64 {
		t.Fatalf("layer_norm ekstrem workspace = %d, want MaxInt64", got)
	}
	if got := kernelWorkspaceBytes(fused, []*Value{huge, param, param, w}, []int64{1, math.MaxInt64}); got != math.MaxInt64 {
		t.Fatalf("fused ekstrem workspace = %d, want MaxInt64", got)
	}
	// Bentuk input tak diketahui: tetap batas atas kecil tanpa panic.
	if got, want := kernelWorkspaceBytes(fused, nil, []int64{4, 6}), int64(6*8); got != want {
		t.Fatalf("fused tanpa input workspace = %d, want %d", got, want)
	}
}

func TestExecutionPlanCarriesKernelMetadata(t *testing.T) {
	g := buildT53AddReluGraph(t)
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	if _, err := FuseGraph(g); err != nil {
		t.Fatalf("FuseGraph: %v", err)
	}
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	var fused *ExecutionStep
	for i, step := range plan.Steps() {
		if step.Op == OpType(FusedAddRelu) {
			copied := plan.Steps()[i]
			fused = &copied
		}
	}
	if fused == nil {
		t.Fatal("fused step missing from plan")
	}
	meta := fused.Metadata
	if meta.PatternID != "fused_add_relu" {
		t.Fatalf("pattern = %q, want fused_add_relu", meta.PatternID)
	}
	if meta.Operation != "fused_add_relu" || meta.DType != dtype.Float32 {
		t.Fatalf("operation/dtype = %s/%v, want fused_add_relu/float32", meta.Operation, meta.DType)
	}
	if meta.Layout != tensor.LayoutContiguous {
		t.Fatalf("layout = %v, want contiguous", meta.Layout)
	}
	if !equalInt64s(meta.Shape, []int64{2}) || !equalInt64s(meta.Strides, []int64{1}) {
		t.Fatalf("shape/strides = %v/%v, want [2]/[1]", meta.Shape, meta.Strides)
	}
	if meta.Alignment != 4 {
		t.Fatalf("alignment = %d, want 4 for float32", meta.Alignment)
	}
	if meta.WorkspaceBytes != 0 {
		t.Fatalf("elementwise workspace = %d, want 0", meta.WorkspaceBytes)
	}
	if !meta.Deterministic {
		t.Fatal("fused op metadata must report deterministic")
	}
	if meta.Backend != compute.BackendReference || meta.Capability != "cpu-reference" {
		t.Fatalf("backend/capability = %v/%q, want reference/cpu-reference", meta.Backend, meta.Capability)
	}
	if meta.Coverage != "reference" {
		t.Fatalf("coverage = %q, want reference", meta.Coverage)
	}
	if meta.Device.ID != "cpu:0" {
		t.Fatalf("device = %v, want cpu:0", meta.Device.ID)
	}

	invocations := plan.KernelInvocations()
	found := false
	for _, inv := range invocations {
		if inv.Op == OpType(FusedAddRelu) {
			found = true
			if inv.Metadata.PatternID != "fused_add_relu" || len(inv.Inputs) != 2 || len(inv.Outputs) != 1 {
				t.Fatalf("invocation = %+v, want fused pattern with 2 inputs 1 output", inv)
			}
		}
	}
	if !found {
		t.Fatal("kernel invocation for fused step missing")
	}
}

func TestKernelMetadataMatMulWorkspaceAndStrides(t *testing.T) {
	g := NewGraph("kernel-meta-matmul")
	a, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	b, _ := g.AddValue(dtype.Float32, []int64{3, 4})
	mm, err := g.AddNode(OpMatMul, a, b)
	if err != nil {
		t.Fatalf("AddNode matmul: %v", err)
	}
	if _, err := g.AddNode(OpOutput, mm.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	var meta KernelMetadata
	found := false
	for _, step := range plan.Steps() {
		if step.Op == OpMatMul {
			meta = step.Metadata
			found = true
		}
	}
	if !found {
		t.Fatal("matmul step missing")
	}
	if meta.PatternID != "" {
		t.Fatalf("plain op pattern = %q, want empty", meta.PatternID)
	}
	if !equalInt64s(meta.Shape, []int64{2, 4}) || !equalInt64s(meta.Strides, []int64{4, 1}) {
		t.Fatalf("shape/strides = %v/%v, want [2 4]/[4 1]", meta.Shape, meta.Strides)
	}
	if meta.WorkspaceBytes != 1024 {
		t.Fatalf("matmul workspace = %d, want 1024 (32-row block x 4 cols x 8 byte accumulators)", meta.WorkspaceBytes)
	}
	if info := plan.Values()[mm.Outputs[0].ID]; info == nil || info.Layout != tensor.LayoutContiguous {
		t.Fatalf("value info layout = %+v, want contiguous", info)
	}
}

func TestStepsMetadataDefensiveCopy(t *testing.T) {
	g := buildT53AddReluGraph(t)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	steps := plan.Steps()
	for i := range steps {
		if len(steps[i].Metadata.Shape) > 0 {
			steps[i].Metadata.Shape[0] = 999
		}
		if len(steps[i].Metadata.Strides) > 0 {
			steps[i].Metadata.Strides[0] = 999
		}
	}
	for _, step := range plan.Steps() {
		for _, v := range append(append([]int64(nil), step.Metadata.Shape...), step.Metadata.Strides...) {
			if v == 999 {
				t.Fatal("plan metadata mutated through Steps() copy")
			}
		}
	}
}

func TestValidateKernelArgumentsRejectsBadOffset(t *testing.T) {
	tt, err := tensor.From[float32]([]float32{1, 2}, 2)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	defer tt.Close()
	arg, err := tensorArgument(tt)
	if err != nil {
		t.Fatalf("tensorArgument: %v", err)
	}
	spec := compute.KernelSpec{Operation: compute.OpAdd, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	validCall := compute.Invocation{Inputs: []compute.Argument{arg}, Outputs: []compute.Argument{arg}}
	if err := ValidateKernelArguments(spec, validCall); err != nil {
		t.Fatalf("valid arguments rejected: %v", err)
	}
	bad := arg
	bad.Offset = int64(1) << 40
	badCall := compute.Invocation{Inputs: []compute.Argument{bad}, Outputs: []compute.Argument{arg}}
	if err := ValidateKernelArguments(spec, badCall); err == nil {
		t.Fatal("out-of-range storage offset should be rejected before dispatch")
	}
}

func TestPlanSelectionShapeAwareSIMDFallback(t *testing.T) {
	// buildT53AddReluGraph uses shape [2] (2 elements), below the SIMD
	// concrete-invocation threshold, so planning must fall back to
	// Reference even when SIMD is preferred.
	g := buildT53AddReluGraph(t)
	selector := NewKernelSelector(BackendPreference{compute.BackendSIMD, compute.BackendReference})
	plan, err := LowerGraph(g, selector, 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	for _, step := range plan.Steps() {
		if step.Op == OpAdd && step.Backend != compute.BackendReference {
			t.Fatalf("small add step backend = %v, want Reference fallback", step.Backend)
		}
		if step.Metadata.Backend != step.Backend {
			t.Fatalf("metadata backend %v disagrees with step backend %v", step.Metadata.Backend, step.Backend)
		}
	}
}

func TestValidateProducedTensorsRejectsMismatch(t *testing.T) {
	g := NewGraph("validate-produced")
	a, _ := g.AddValue(dtype.Float32, []int64{2})
	add, err := g.AddNode(OpAdd, a, a)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	relu, err := g.AddNode(OpRelu, add.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode relu: %v", err)
	}
	if _, err := g.AddNode(OpOutput, relu.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	exec := &CPUExecutor{plan: plan}
	var reluStep *ExecutionStep
	for _, step := range plan.Steps() {
		if step.Op == OpRelu {
			copied := step
			reluStep = &copied
		}
	}
	if reluStep == nil {
		t.Fatal("relu step missing")
	}
	good, err := tensor.From[float32]([]float32{1, 2}, 2)
	if err != nil {
		t.Fatalf("tensor good: %v", err)
	}
	defer good.Close()
	bad, err := tensor.From[float32]([]float32{1, 2, 3}, 3)
	if err != nil {
		t.Fatalf("tensor bad: %v", err)
	}
	defer bad.Close()
	out, err := tensor.From[float32]([]float32{0, 0}, 2)
	if err != nil {
		t.Fatalf("tensor out: %v", err)
	}
	defer out.Close()
	if err := exec.validateProducedTensors(reluStep, []*tensor.Tensor{good}, out); err != nil {
		t.Fatalf("matching produced tensor rejected: %v", err)
	}
	if err := exec.validateProducedTensors(reluStep, []*tensor.Tensor{bad}, out); err == nil {
		t.Fatal("mismatched produced input shape should be rejected before dispatch")
	}
}

func buildT55MatMulGraph(t *testing.T) (*Graph, *Value, *Value) {
	t.Helper()
	g := NewGraph("t55-matmul")
	a, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	b, _ := g.AddValue(dtype.Float32, []int64{3, 4})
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
	return g, a, b
}

func TestPlanExplainDispatchAndWorkspaceTotal(t *testing.T) {
	g, _, _ := buildT55MatMulGraph(t)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	total, err := plan.WorkspaceBytes()
	if err != nil {
		t.Fatalf("WorkspaceBytes: %v", err)
	}
	if total != 1024 {
		t.Fatalf("total workspace = %d, want 1024 (blocked matmul accumulator only)", total)
	}
	explanation := plan.ExplainDispatch()
	if explanation.GraphID != plan.GraphID() {
		t.Fatalf("explanation graph = %d, want %d", explanation.GraphID, plan.GraphID())
	}
	found := false
	for _, step := range explanation.Steps {
		if step.Op == OpMatMul {
			found = true
			if !step.Supported {
				t.Fatalf("matmul step should be supported: %+v", step)
			}
			if step.WorkspaceBytes != 1024 || step.Operation != "matmul" || step.Coverage != "reference" {
				t.Fatalf("matmul explanation = %+v, want workspace 1024 reference coverage", step)
			}
		}
	}
	if !found {
		t.Fatal("matmul explanation missing")
	}
}

func TestCPUExecutorWorkspaceBudgetRejects(t *testing.T) {
	g, a, b := buildT55MatMulGraph(t)
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	ta, err := tensor.From[float32]([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatalf("tensor a: %v", err)
	}
	defer ta.Close()
	tb, err := tensor.From[float32]([]float32{1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0}, 3, 4)
	if err != nil {
		t.Fatalf("tensor b: %v", err)
	}
	defer tb.Close()
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		t.Fatalf("NewDefaultCPURegistry: %v", err)
	}
	defer registry.Close()

	smallExec, err := NewCPUExecutor(plan, registry)
	if err != nil {
		t.Fatalf("NewCPUExecutor: %v", err)
	}
	smallExec.WithMaxWorkspaceBytes(16)
	smallEngine := NewExecutionEngine(plan, smallExec)
	smallEngine.SetInputValue(a.ID, ta)
	smallEngine.SetInputValue(b.ID, tb)
	if err := smallEngine.Run(context.Background(), nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("budget-exceeded error = %v, want ErrInvalidArgument", err)
	}

	okExec, err := NewCPUExecutor(plan, registry)
	if err != nil {
		t.Fatalf("NewCPUExecutor ok: %v", err)
	}
	okExec.WithMaxWorkspaceBytes(1024)
	okEngine := NewExecutionEngine(plan, okExec)
	okEngine.SetInputValue(a.ID, ta)
	okEngine.SetInputValue(b.ID, tb)
	if err := okEngine.Run(context.Background(), nil); err != nil {
		t.Fatalf("within-budget run: %v", err)
	}
}
