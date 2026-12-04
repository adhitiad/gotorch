package compiler

import (
	"context"
	"errors"
	"fmt"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// RunEager executes a graph node-by-node in topological insertion order without
// building an execution plan. It is used as an explicit fallback for graphs or
// operators that cannot be compiled through the lowering pipeline.
//
// Supported ops: add, mul, matmul, relu, placeholder, constant, output, and
// fused add/mul/matmul-relu chains. Inputs must be provided for placeholder
// values; constant values are read from graph constant storage when available.
func RunEager(ctx context.Context, g *Graph, inputs map[ValueID]any) (map[ValueID]*tensor.Tensor, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := g.Validate(); err != nil {
		return nil, err
	}
	values := make(map[ValueID]*tensor.Tensor, len(g.Values()))
	for id, v := range inputs {
		tv, ok := v.(*tensor.Tensor)
		if !ok {
			return nil, fmt.Errorf("%w: input value %d is not *tensor.Tensor", errs.ErrInvalidArgument, id)
		}
		values[id] = tv
	}
	for _, vid := range g.SortedValueIDs() {
		if _, exists := values[vid]; exists {
			continue
		}
		data, ok := g.GetConstantValue(vid)
		if !ok {
			continue
		}
		v, ok := g.Value(vid)
		if !ok {
			continue
		}
		t, err := constantTensor(v.DType, v.Shape, data)
		if err != nil {
			return nil, fmt.Errorf("constant value %d: %w", vid, err)
		}
		values[vid] = t
	}

	for _, n := range g.Nodes() {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if err := runEagerNode(ctx, g, n, values); err != nil {
			return nil, err
		}
	}

	out := make(map[ValueID]*tensor.Tensor)
	for _, n := range g.Nodes() {
		if n.Op != OpOutput {
			continue
		}
		if len(n.Outputs) > 0 {
			if tv, ok := values[n.Outputs[0].ID]; ok {
				out[n.Outputs[0].ID] = tv
			}
		}
	}
	return out, nil
}

func runEagerNode(ctx context.Context, g *Graph, n *Node, values map[ValueID]*tensor.Tensor) error {
	inTensors := make([]*tensor.Tensor, 0, len(n.Inputs))
	for _, in := range n.Inputs {
		tv, ok := values[in.ID]
		if !ok {
			return fmt.Errorf("%w: eager node %d (%s) input %d not available", errs.ErrInvalidArgument, n.ID, n.Op, in.ID)
		}
		inTensors = append(inTensors, tv)
	}

	switch n.Op {
	case OpPlaceholder:
		if len(n.Outputs) == 0 {
			return fmt.Errorf("%w: placeholder node %d has no output", errs.ErrInvalidArgument, n.ID)
		}
		if _, ok := values[n.Outputs[0].ID]; ok {
			return nil
		}
		return fmt.Errorf("%w: placeholder value %d not provided", errs.ErrInvalidArgument, n.Outputs[0].ID)
	case OpConstant:
		if len(n.Outputs) == 0 {
			return fmt.Errorf("%w: constant node %d has no output", errs.ErrInvalidArgument, n.ID)
		}
		if _, ok := values[n.Outputs[0].ID]; ok {
			return nil
		}
		data, ok := g.GetConstantValue(n.Outputs[0].ID)
		if !ok {
			return fmt.Errorf("%w: constant value for node %d not found", errs.ErrInvalidArgument, n.ID)
		}
		out := n.Outputs[0]
		t, err := constantTensor(out.DType, out.Shape, data)
		if err != nil {
			return err
		}
		values[out.ID] = t
		return nil
	case OpOutput:
		if len(inTensors) != 1 || len(n.Outputs) != 1 {
			return fmt.Errorf("%w: output node %d expects 1 input and 1 output", errs.ErrInvalidArgument, n.ID)
		}
		values[n.Outputs[0].ID] = inTensors[0]
		return nil
	case OpAdd, OpMul, OpRelu, OpMatMul:
		return runEagerCompute(ctx, n, inTensors, values)
	case "fused_add_relu":
		return runEagerFusedAddRelu(ctx, n, inTensors, values)
	case "fused_matmul_relu":
		return runEagerFusedMatMulRelu(ctx, n, inTensors, values)
	case "fused_mul_add", "fused_add_add", "fused_mul_mul":
		return runEagerFused3(ctx, n, inTensors, values)
	default:
		return fmt.Errorf("%w: eager fallback does not support op %q", errs.ErrUnsupportedOperation, n.Op)
	}
}

func runEagerCompute(ctx context.Context, n *Node, ins []*tensor.Tensor, values map[ValueID]*tensor.Tensor) error {
	if len(n.Outputs) != 1 {
		return fmt.Errorf("%w: node %d (%s) expects 1 output", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	outInfo := n.Outputs[0]
	out, err := tensor.NewTensor(outInfo.DType, outInfo.Shape...)
	if err != nil {
		return err
	}
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		_ = out.Close()
		return err
	}
	defer registry.Close()
	if err := runComputeOnRegistry(ctx, registry, string(n.Op), ins, out); err != nil {
		_ = out.Close()
		return fmt.Errorf("node %d (%s): %w", n.ID, n.Op, err)
	}
	values[outInfo.ID] = out
	return nil
}

func runEagerFusedAddRelu(ctx context.Context, n *Node, ins []*tensor.Tensor, values map[ValueID]*tensor.Tensor) error {
	if len(ins) != 2 || len(n.Outputs) != 1 {
		return fmt.Errorf("%w: node %d (%s) expects 2 inputs and 1 output", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	outInfo := n.Outputs[0]
	tmp, err := tensor.NewTensor(outInfo.DType, outInfo.Shape...)
	if err != nil {
		return err
	}
	defer tmp.Close()
	out, err := tensor.NewTensor(outInfo.DType, outInfo.Shape...)
	if err != nil {
		return err
	}
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		_ = out.Close()
		return err
	}
	defer registry.Close()
	if err := runComputeOnRegistry(ctx, registry, "add", ins, tmp); err != nil {
		_ = out.Close()
		return err
	}
	if err := runComputeOnRegistry(ctx, registry, "relu", []*tensor.Tensor{tmp}, out); err != nil {
		_ = out.Close()
		return err
	}
	values[outInfo.ID] = out
	return nil
}

func runEagerFusedMatMulRelu(ctx context.Context, n *Node, ins []*tensor.Tensor, values map[ValueID]*tensor.Tensor) error {
	if len(ins) != 2 || len(n.Outputs) != 1 {
		return fmt.Errorf("%w: node %d (%s) expects 2 inputs and 1 output", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	outInfo := n.Outputs[0]
	tmp, err := tensor.NewTensor(outInfo.DType, outInfo.Shape...)
	if err != nil {
		return err
	}
	defer tmp.Close()
	out, err := tensor.NewTensor(outInfo.DType, outInfo.Shape...)
	if err != nil {
		return err
	}
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		_ = out.Close()
		return err
	}
	defer registry.Close()
	if err := runComputeOnRegistry(ctx, registry, "matmul", ins, tmp); err != nil {
		_ = out.Close()
		return err
	}
	if err := runComputeOnRegistry(ctx, registry, "relu", []*tensor.Tensor{tmp}, out); err != nil {
		_ = out.Close()
		return err
	}
	values[outInfo.ID] = out
	return nil
}

func runEagerFused3(ctx context.Context, n *Node, ins []*tensor.Tensor, values map[ValueID]*tensor.Tensor) error {
	if len(ins) != 3 || len(n.Outputs) != 1 {
		return fmt.Errorf("%w: node %d (%s) expects 3 inputs and 1 output", errs.ErrInvalidArgument, n.ID, n.Op)
	}
	var op1, op2 string
	switch n.Op {
	case "fused_mul_add":
		op1, op2 = "mul", "add"
	case "fused_add_add":
		op1, op2 = "add", "add"
	case "fused_mul_mul":
		op1, op2 = "mul", "mul"
	default:
		return fmt.Errorf("%w: unsupported fused op %q", errs.ErrUnsupportedOperation, n.Op)
	}
	outInfo := n.Outputs[0]
	tmp, err := tensor.NewTensor(outInfo.DType, outInfo.Shape...)
	if err != nil {
		return err
	}
	defer tmp.Close()
	out, err := tensor.NewTensor(outInfo.DType, outInfo.Shape...)
	if err != nil {
		return err
	}
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		_ = out.Close()
		return err
	}
	defer registry.Close()
	if err := runComputeOnRegistry(ctx, registry, op1, []*tensor.Tensor{ins[0], ins[1]}, tmp); err != nil {
		_ = out.Close()
		return err
	}
	if err := runComputeOnRegistry(ctx, registry, op2, []*tensor.Tensor{tmp, ins[2]}, out); err != nil {
		_ = out.Close()
		return err
	}
	values[outInfo.ID] = out
	return nil
}

func runComputeOnRegistry(ctx context.Context, registry *compute.Registry, op string, ins []*tensor.Tensor, out *tensor.Tensor) error {
	inArgs := make([]compute.Argument, 0, len(ins))
	for i, in := range ins {
		arg, err := tensorArgument(in)
		if err != nil {
			return fmt.Errorf("input %d: %w", i, err)
		}
		inArgs = append(inArgs, arg)
	}
	outArg, err := tensorArgument(out)
	if err != nil {
		return fmt.Errorf("output: %w", err)
	}
	spec := compute.KernelSpec{Operation: op, DType: outArg.Metadata.DType(), Layout: tensor.LayoutContiguous}
	call := compute.Invocation{Inputs: inArgs, Outputs: []compute.Argument{outArg}}
	return registry.Execute(ctx, spec, call)
}

// RunCPU lowers and executes a graph on the default CPU backend. The returned
// map contains output-node value tensors keyed by output value ID.
func RunCPU(ctx context.Context, g *Graph, inputs map[ValueID]any) (map[ValueID]*tensor.Tensor, error) {
	return RunCPUWithSelector(ctx, g, NewKernelSelector(nil), 1, inputs)
}

// RunCPUWithSelector lowers and executes a graph on CPU using selector and
// maxWorkers. The returned map contains output-node value tensors keyed by
// output value ID.
func RunCPUWithSelector(ctx context.Context, g *Graph, selector *KernelSelector, maxWorkers int, inputs map[ValueID]any) (map[ValueID]*tensor.Tensor, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	plan, err := LowerGraph(g, selector, maxWorkers)
	if err != nil {
		return nil, err
	}
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		return nil, err
	}
	defer registry.Close()
	exec, err := NewCPUExecutor(plan, registry)
	if err != nil {
		return nil, err
	}
	if err := exec.LoadConstants(g); err != nil {
		_ = exec.Close()
		return nil, err
	}
	engine := NewExecutionEngine(plan, exec)
	for id, v := range inputs {
		engine.SetInputValue(id, v)
	}
	var seeded []*tensor.Tensor
	for _, vid := range g.SortedValueIDs() {
		if _, ok := inputs[vid]; ok {
			continue
		}
		data, ok := g.GetConstantValue(vid)
		if !ok {
			continue
		}
		v, ok := g.Value(vid)
		if !ok {
			continue
		}
		t, err := constantTensor(v.DType, v.Shape, data)
		if err != nil {
			for _, s := range seeded {
				_ = s.Close()
			}
			_ = exec.Close()
			return nil, fmt.Errorf("constant value %d: %w", vid, err)
		}
		seeded = append(seeded, t)
		engine.SetInputValue(vid, t)
	}
	runErr := engine.Run(ctx, nil)
	if runErr != nil {
		for _, s := range seeded {
			_ = s.Close()
		}
		_ = exec.Close()
		return nil, runErr
	}
	outs := collectEngineTensorOutputs(g, engine)
	keep := make(map[*tensor.Tensor]bool, len(outs))
	for _, t := range outs {
		keep[t] = true
	}
	for _, s := range seeded {
		if !keep[s] {
			_ = s.Close()
		}
	}
	for _, t := range exec.constants {
		if t != nil && !keep[t] {
			_ = t.Close()
		}
	}
	exec.constants = nil
	return outs, nil
}

// RunCPUWithEagerFallback tries compiled CPU execution and falls back to eager
// execution when the graph/operator cannot be compiled by the current CPU
// lowering path.
func RunCPUWithEagerFallback(ctx context.Context, g *Graph, inputs map[ValueID]any) (map[ValueID]*tensor.Tensor, bool, error) {
	return RunCPUWithSelectorAndEagerFallback(ctx, g, NewKernelSelector(nil), 1, inputs)
}

// RunCPUWithSelectorAndEagerFallback tries compiled CPU execution with the
// provided selector and falls back to eager execution when lowering/compilation
// fails with unsupported operation or unsupported backend.
func RunCPUWithSelectorAndEagerFallback(ctx context.Context, g *Graph, selector *KernelSelector, maxWorkers int, inputs map[ValueID]any) (map[ValueID]*tensor.Tensor, bool, error) {
	out, err := RunCPUWithSelector(ctx, g, selector, maxWorkers, inputs)
	if err == nil {
		return out, false, nil
	}
	if !isFallbackCompileError(err) {
		return nil, false, err
	}
	eagerOut, eagerErr := RunEager(ctx, g, inputs)
	if eagerErr != nil {
		return nil, true, fmt.Errorf("compiled execution unavailable (%v); eager fallback failed: %w", err, eagerErr)
	}
	return eagerOut, true, nil
}

func isFallbackCompileError(err error) bool {
	return errors.Is(err, errs.ErrUnsupportedOperation) || errors.Is(err, errs.ErrUnsupportedBackend)
}

func collectEngineTensorOutputs(g *Graph, engine *ExecutionEngine) map[ValueID]*tensor.Tensor {
	out := make(map[ValueID]*tensor.Tensor)
	if g == nil || engine == nil {
		return out
	}
	all := engine.Outputs()
	for _, n := range g.Nodes() {
		if n.Op != OpOutput || len(n.Outputs) == 0 {
			continue
		}
		vid := n.Outputs[0].ID
		if tv, ok := all[vid].(*tensor.Tensor); ok {
			out[vid] = tv
		}
	}
	return out
}
