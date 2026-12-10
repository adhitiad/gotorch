package compiler

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Bug hunt B1: constant-fold ReLU harus mempertahankan NaN seperti
// runtime (reluFloat64), bukan memetakannya ke 0.
func TestBughuntConstantFoldReluPreservesNaN(t *testing.T) {
	g := NewGraph("fold-nan")
	cn, err := g.AddNode(OpConstant)
	if err != nil {
		t.Fatal(err)
	}
	cout := cn.Outputs[0]
	cout.DType = dtype.Float64
	cout.Shape = []int64{1}
	if err := g.SetConstantValue(cout.ID, []float64{math.NaN()}); err != nil {
		t.Fatal(err)
	}
	relu, err := g.AddNode(OpRelu, cout)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := g.AddNode(OpOutput, relu.Outputs[0]); err != nil {
		t.Fatal(err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatal(err)
	}
	outs, err := RunCPU(context.Background(), g, nil)
	if err != nil {
		t.Fatal(err)
	}
	plain := firstOutputTensor(t, outs)
	defer plain.Close()
	plainVals, err := tensor.Read[float64](plain)
	if err != nil {
		t.Fatal(err)
	}
	if !math.IsNaN(plainVals[0]) {
		t.Fatalf("unfolded relu(NaN)=%v, want NaN", plainVals[0])
	}

	clone, err := g.Clone()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := RunPipeline(clone, &PassConfig{}); err != nil {
		t.Fatal(err)
	}
	outs2, err := RunCPU(context.Background(), clone, nil)
	if err != nil {
		t.Fatal(err)
	}
	folded := firstOutputTensor(t, outs2)
	defer folded.Close()
	foldedVals, err := tensor.Read[float64](folded)
	if err != nil {
		t.Fatal(err)
	}
	if !math.IsNaN(foldedVals[0]) {
		t.Fatalf("constant-folded relu(NaN)=%v, want NaN (runtime semantics)", foldedVals[0])
	}
}

// Bug hunt B3 (inferensi): kernel raksasa dengan dilation membuat
// effective overflow menjadi positif palsu; inferensi harus menolak.
func TestBughuntConvInferenceOverflowRejected(t *testing.T) {
	g := NewGraph("conv-overflow")
	x, _ := g.AddValue(dtype.Float32, []int64{1, 1, 10, 1})
	w, _ := g.AddValue(dtype.Float32, []int64{1, 1, math.MaxInt64, 1})
	conv, err := g.AddNodeWithAttrs(OpConv2D, NodeAttrs{AttrDilation: []int{2, 1}}, x, w)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := g.AddNode(OpOutput, conv.Outputs[0]); err != nil {
		t.Fatal(err)
	}
	if _, err := InferGraph(g); err == nil {
		t.Fatal("overflowing conv shape accepted by inference")
	}
	if _, err := LowerGraph(g, NewKernelSelector(nil), 1); err == nil {
		t.Fatal("overflowing conv shape accepted by LowerGraph")
	}
}

// Bug hunt B4: ApplyToExecutionPlan harus benar-benar mengubah plan.
func TestBughuntApplyToExecutionPlanTakesEffect(t *testing.T) {
	g := NewGraph("placement-apply")
	a, _ := g.AddValue(dtype.Float32, []int64{64})
	b, _ := g.AddValue(dtype.Float32, []int64{64})
	add, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := g.AddNode(OpOutput, add.Outputs[0]); err != nil {
		t.Fatal(err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatal(err)
	}
	selector := NewKernelSelector(BackendPreference{compute.BackendSIMD, compute.BackendReference})
	plan, err := NewExecutionPlan(g, selector, 1)
	if err != nil {
		t.Fatal(err)
	}
	if got := plan.Steps()[0].Backend; got != compute.BackendSIMD {
		t.Fatalf("precondition: step backend=%v, want SIMD", got)
	}
	placement := NewGraphPlacement()
	placement.Add(PlacementDecision{
		NodeID:  add.ID,
		Op:      OpAdd,
		DType:   dtype.Float64,
		Backend: PlacementBackendCPU,
		Device:  accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"},
		Reason:  "bughunt",
	})
	if err := placement.ApplyToExecutionPlan(plan); err != nil {
		t.Fatal(err)
	}
	step := plan.Steps()[0]
	if step.Backend != compute.BackendReference {
		t.Fatalf("after ApplyToExecutionPlan backend=%v, want Reference (CPU placement)", step.Backend)
	}
	if step.Kernel.DType != dtype.Float64 {
		t.Fatalf("after ApplyToExecutionPlan kernel dtype=%v, want Float64", step.Kernel.DType)
	}
}

// Bug hunt B5: salinan defensif Steps() tidak boleh berbagi backing
// array KernelSpec dengan plan.
func TestBughuntStepsKernelSlicesDeepCopied(t *testing.T) {
	g := NewGraph("steps-copy")
	in, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	sum, err := g.AddNodeWithAttrs(OpSumAxes, NodeAttrs{AttrAxes: []int{1}}, in)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := g.AddNode(OpOutput, sum.Outputs[0]); err != nil {
		t.Fatal(err)
	}
	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatal(err)
	}
	first := plan.Steps()
	if len(first[0].Kernel.Axes) != 1 || first[0].Kernel.Axes[0] != 1 {
		t.Fatalf("precondition axes=%v", first[0].Kernel.Axes)
	}
	first[0].Kernel.Axes[0] = 0
	again := plan.Steps()
	if again[0].Kernel.Axes[0] != 1 {
		t.Fatalf("mutating Steps() copy corrupted plan axes: %v", again[0].Kernel.Axes)
	}
}

// Bug hunt B6: slot reuse memory plan harus menghormati SEMUA
// consumer value lama, bukan hanya yang terakhir menurut indeks —
// nilai D tidak boleh memakai slot A ketika Add(A, U2) masih dapat
// berjalan paralel dengan producer D.
func TestBughuntMemoryPlanReuseRespectsAllConsumers(t *testing.T) {
	g := NewGraph("mem-reuse")
	x, _ := g.AddValue(dtype.Float32, []int64{2})
	mkNode := func(op OpType, in ...*Value) *Node {
		t.Helper()
		n, err := g.AddNode(op, in...)
		if err != nil {
			t.Fatal(err)
		}
		return n
	}
	aNode := mkNode(OpRelu, x)
	u1 := mkNode(OpRelu, x)
	u2 := mkNode(OpRelu, u1.Outputs[0])
	bNode := mkNode(OpAdd, aNode.Outputs[0], u2.Outputs[0])
	cNode := mkNode(OpRelu, aNode.Outputs[0])
	dNode := mkNode(OpRelu, cNode.Outputs[0])
	eNode := mkNode(OpRelu, dNode.Outputs[0])
	if _, err := g.AddNode(OpOutput, bNode.Outputs[0]); err != nil {
		t.Fatal(err)
	}
	if _, err := g.AddNode(OpOutput, eNode.Outputs[0]); err != nil {
		t.Fatal(err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatal(err)
	}
	plan, err := LowerGraph(g, NewKernelSelector(nil), 2)
	if err != nil {
		t.Fatal(err)
	}
	memPlan, err := NewMemoryPlan(g, plan)
	if err != nil {
		t.Fatal(err)
	}
	aID := aNode.Outputs[0].ID
	dID := dNode.Outputs[0].ID
	if memPlan.AllocatorID(dID) == memPlan.AllocatorID(aID) {
		t.Fatalf("D reuses A's slot %d while step Add(A,U2) may run parallel with D's producer", memPlan.AllocatorID(aID))
	}
}

// Bug hunt B7: graph dengan node OpPlaceholder eksplisit harus dapat
// dieksekusi compiled lewat seeding output ID, seperti RunEager.
func TestBughuntPlaceholderSeededByOutput(t *testing.T) {
	g := NewGraph("placeholder-exec")
	ph, err := g.AddNode(OpPlaceholder)
	if err != nil {
		t.Fatal(err)
	}
	phOut := ph.Outputs[0]
	phOut.DType = dtype.Float64
	phOut.Shape = []int64{2}
	relu, err := g.AddNode(OpRelu, phOut)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := g.AddNode(OpOutput, relu.Outputs[0]); err != nil {
		t.Fatal(err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatal(err)
	}
	xt, err := tensor.From([]float64{-1, 3}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer xt.Close()
	outs, err := RunCPU(context.Background(), g, map[ValueID]any{phOut.ID: xt})
	if err != nil {
		t.Fatalf("placeholder graph RunCPU: %v", err)
	}
	out := firstOutputTensor(t, outs)
	defer out.Close()
	vals, err := tensor.Read[float64](out)
	if err != nil {
		t.Fatal(err)
	}
	if vals[0] != 0 || vals[1] != 3 {
		t.Fatalf("relu(placeholder)=%v, want [0 3]", vals)
	}
}
