package compiler

import (
	"context"
	"fmt"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestDifferentialOptimizedVsEagerMatMulRelu compares compiled+optimized
// graph execution (with MatMul+Relu fusion) against an eager reference.
func TestDifferentialOptimizedVsEagerMatMulRelu(t *testing.T) {
	g := NewGraph("diff-opt-matmul-relu")
	a, _ := g.AddValue(dtype.Float32, []int64{2, 3})
	b, _ := g.AddValue(dtype.Float32, []int64{3, 2})
	nMatMul, _ := g.AddNode(OpMatMul, a, b)
	nRelu, _ := g.AddNode(OpRelu, nMatMul.Outputs[0])
	if _, err := g.AddNode(OpOutput, nRelu.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}

	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}

	av := []float32{1, 2, 3, 4, 5, 6}
	bv := []float32{1, 2, 3, 4, 5, 6}

	tA, err := tensor.From[float32](av, 2, 3)
	if err != nil {
		t.Fatalf("tensor.From a: %v", err)
	}
	tB, err := tensor.From[float32](bv, 3, 2)
	if err != nil {
		t.Fatalf("tensor.From b: %v", err)
	}

	// Optimized: fuse MatMul+Relu first, then plan.
	if _, err := FuseGraph(g); err != nil {
		t.Fatalf("FuseGraph: %v", err)
	}
	plan, err := NewExecutionPlan(g, nil, 1)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}
	exec := newReferenceExecutor()
	engine := NewExecutionEngine(plan, exec)
	engine.SetInputValue(a.ID, tA)
	engine.SetInputValue(b.ID, tB)
	if err := engine.Run(context.Background(), nil); err != nil {
		t.Fatalf("engine.Run: %v", err)
	}

	// Eager reference: matmul then relu.
	matMulResult := eagerMatMul(av, bv, 2, 3, 2)
	// [[1,2,3],[4,5,6]] @ [[1,2],[3,4],[5,6]] = [[22,28],[49,64]]
	reluResult := eagerRelu(matMulResult)
	tEager, err := tensor.From[float32](reluResult, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From eager: %v", err)
	}

	var outValID ValueID
	for _, n := range g.Nodes() {
		if n.Op == OpOutput {
			outValID = n.Outputs[0].ID
			break
		}
	}
	if outValID == 0 {
		t.Fatal("no output node found after fusion")
	}

	compiledTensor, ok := exec.Output(outValID)
	if !ok {
		t.Fatal("compiled output tensor not found after fusion")
	}

	if !compareTensors(t, compiledTensor, tEager, "optimized matmul-relu") {
		t.Fatal("optimized vs eager mismatch")
	}

	closeAll(t, tA, tB, tEager, compiledTensor)
}

// TestDifferentialOptimizedVsEagerElementwiseChain compares compiled+optimized
// graph execution (with elementwise chain fusion: add+mul) against eager.
func TestDifferentialOptimizedVsEagerElementwiseChain(t *testing.T) {
	g := NewGraph("diff-opt-elemwise-chain")
	in1, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	in3, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	nAdd, _ := g.AddNode(OpAdd, in1, in2)
	nMul, _ := g.AddNode(OpMul, nAdd.Outputs[0], in3)
	if _, err := g.AddNode(OpOutput, nMul.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}

	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}

	av := []float32{1, 2, 3, 4}
	bv := []float32{5, 6, 7, 8}
	cv := []float32{2, 2, 2, 2}

	tA, err := tensor.From[float32](av, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From a: %v", err)
	}
	tB, err := tensor.From[float32](bv, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From b: %v", err)
	}
	tC, err := tensor.From[float32](cv, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From c: %v", err)
	}

	// Optimized: fuse Add+Mul (elementwise chain) first, then plan.
	if _, err := FuseGraph(g); err != nil {
		t.Fatalf("FuseGraph: %v", err)
	}
	plan, err := NewExecutionPlan(g, nil, 1)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}
	exec := newReferenceExecutor()
	engine := NewExecutionEngine(plan, exec)
	engine.SetInputValue(in1.ID, tA)
	engine.SetInputValue(in2.ID, tB)
	engine.SetInputValue(in3.ID, tC)
	if err := engine.Run(context.Background(), nil); err != nil {
		t.Fatalf("engine.Run: %v", err)
	}

	// Eager reference: (a + b) * c
	addResult := eagerAdd(av, bv)
	mulResult := eagerMul(addResult, cv)
	tEager, err := tensor.From[float32](mulResult, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From eager: %v", err)
	}

	var outValID ValueID
	for _, n := range g.Nodes() {
		if n.Op == OpOutput {
			outValID = n.Outputs[0].ID
			break
		}
	}
	if outValID == 0 {
		t.Fatal("no output node found after fusion")
	}

	compiledTensor, ok := exec.Output(outValID)
	if !ok {
		t.Fatal("compiled output tensor not found after fusion")
	}

	if !compareTensors(t, compiledTensor, tEager, "optimized elementwise chain") {
		t.Fatal("optimized vs eager mismatch")
	}

	closeAll(t, tA, tB, tC, tEager, compiledTensor)
}

// TestDifferentialOptimizedPipelineVsEager compares full optimized pipeline
// (shape_propagation + constant_fold + CSE + DCE + layout_propagation + fusion)
// against eager reference.
func TestDifferentialOptimizedPipelineVsEager(t *testing.T) {
	g := NewGraph("diff-opt-pipeline")
	in1, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	in2, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	in3, _ := g.AddValue(dtype.Float32, []int64{2, 2})
	nAdd1, _ := g.AddNode(OpAdd, in1, in2)
	if _, err := g.AddNode(OpAdd, in1, in2); err != nil { // CSE candidate: same inputs as nAdd1
		t.Fatalf("AddNode: %v", err)
	}
	nMul, _ := g.AddNode(OpMul, nAdd1.Outputs[0], in3)
	nRelu, _ := g.AddNode(OpRelu, nMul.Outputs[0])
	if _, err := g.AddNode(OpOutput, nRelu.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}

	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}

	av := []float32{1.0, 2.0, 3.0, 4.0}
	bv := []float32{5.0, 6.0, 7.0, 8.0}
	cv := []float32{2.0, 2.0, 2.0, 2.0}

	tA, err := tensor.From[float32](av, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From a: %v", err)
	}
	tB, err := tensor.From[float32](bv, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From b: %v", err)
	}
	tC, err := tensor.From[float32](cv, 2, 2)
	if err != nil {
		t.Fatalf("tensor.From c: %v", err)
	}

	// Clone to preserve eager reference graph.
	eagerRef, err := g.Clone()
	if err != nil {
		t.Fatalf("Clone: %v", err)
	}

	// Run optimized pipeline on g.
	diags, err := RunPipeline(g, nil)
	if err != nil {
		t.Fatalf("RunPipeline: %v", err)
	}
	_ = diags
	plan, err := NewExecutionPlan(g, nil, 1)
	if err != nil {
		t.Fatalf("NewExecutionPlan: %v", err)
	}
	exec := newReferenceExecutor()
	engine := NewExecutionEngine(plan, exec)
	engine.SetInputValue(in1.ID, tA)
	engine.SetInputValue(in2.ID, tB)
	engine.SetInputValue(in3.ID, tC)
	if err := engine.Run(context.Background(), nil); err != nil {
		t.Fatalf("engine.Run: %v", err)
	}

	// Eager reference: run on cloned unoptimized graph.
	eagerExec := newReferenceExecutor()
	if err := runEagerOnGraph(context.Background(), eagerRef, map[ValueID]any{
		in1.ID: tA, in2.ID: tB, in3.ID: tC,
	}, eagerExec); err != nil {
		t.Fatalf("runEagerOnGraph: %v", err)
	}

	var outValID ValueID
	for _, n := range g.Nodes() {
		if n.Op == OpOutput {
			outValID = n.Outputs[0].ID
			break
		}
	}
	if outValID == 0 {
		t.Fatal("no output node found after optimization")
	}

	compiledTensor, ok := exec.Output(outValID)
	if !ok {
		t.Fatal("compiled output tensor not found after optimization")
	}

	// Find eager output: the output value of the last non-output producer
	// node in the cloned graph (the node whose output feeds OpOutput).
	var eagerOutValID ValueID
	for _, n := range eagerRef.Nodes() {
		if n.Op == OpOutput || n.Op == OpPlaceholder {
			continue
		}
		if len(n.Outputs) > 0 {
			eagerOutValID = n.Outputs[0].ID
		}
	}
	if eagerOutValID == 0 {
		t.Fatal("no eager output value found")
	}
	eagerTensor, ok := eagerExec.Output(eagerOutValID)
	if !ok {
		t.Fatal("eager output tensor not found")
	}

	if !compareTensors(t, compiledTensor, eagerTensor, "optimized pipeline vs eager") {
		t.Fatal("optimized pipeline vs eager mismatch")
	}

	closeAll(t, tA, tB, tC, compiledTensor, eagerTensor)
}

// runEagerOnGraph executes a graph eagerly using the given executor, wiring
// node outputs to downstream inputs via stepResults.
func runEagerOnGraph(ctx context.Context, g *Graph, inputs map[ValueID]any, exec *referenceExecutor) error {
	stepResults := make(map[ValueID]any, len(inputs))
	for id, val := range inputs {
		stepResults[id] = val
	}
	outputs := make(map[ValueID]any)
	for _, n := range g.Nodes() {
		if n.Op == OpPlaceholder || n.Op == OpOutput {
			continue
		}
		nodeInputs := make(map[ValueID]any)
		for _, in := range n.Inputs {
			val, ok := stepResults[in.ID]
			if !ok {
				val, ok = inputs[in.ID]
				if !ok {
					return fmt.Errorf("%w: eager node %d input %d not available", errs.ErrInvalidArgument, n.ID, in.ID)
				}
			}
			nodeInputs[in.ID] = val
		}
		nodeOutputs := make(map[ValueID]any)
		if err := exec.Execute(ctx, &ExecutionStep{
			ID:      n.ID,
			Op:      n.Op,
			Inputs:  valueIDs(n.Inputs),
			Outputs: valueIDs(n.Outputs),
		}, nodeInputs, nodeOutputs); err != nil {
			return err
		}
		for _, out := range n.Outputs {
			if val, ok := nodeOutputs[out.ID]; ok {
				stepResults[out.ID] = val
				outputs[out.ID] = val
			}
		}
	}
	return nil
}
