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
// Supported ops: the compute-backed elementwise/nary ops dispatched in
// runEagerNode (add/sub/mul/div, matmul, relu/sigmoid/tanh/exp/log/sqrt,
// reductions, transpose, reshape, conv2d, softmax, concat), the fused ops,
// the custom gather op, and the placeholder/constant/output markers. Inputs must be provided for
// placeholder values; constant values are read from graph constant storage
// when available. Tensor ownership: on success only returned output tensors
// stay open (intermediates and seeded constants owned by this call are
// closed); on error every tensor created by this call is closed and nil is
// returned. Caller-supplied input tensors are never closed.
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
	callerOwned := make(map[*tensor.Tensor]bool, len(inputs))
	for id, v := range inputs {
		tv, ok := v.(*tensor.Tensor)
		if !ok {
			return nil, fmt.Errorf("%w: input value %d is not *tensor.Tensor", errs.ErrInvalidArgument, id)
		}
		values[id] = tv
		callerOwned[tv] = true
	}
	// closeOwned menutup tensor yang dibuat panggilan ini sendiri
	// (konstanta seeded dan hasil node) kecuali yang diserahkan ke
	// pemanggil sebagai output. Tensor input pemanggil tidak pernah
	// ditutup; pada jalur error semua tensor milik panggilan ditutup
	// sehingga tidak ada output parsial yang terekspos (nil) dan tidak
	// ada tensor produksi yang bocor.
	closeOwned := func(keep map[*tensor.Tensor]bool) {
		closed := make(map[*tensor.Tensor]bool)
		for _, tv := range values {
			if tv == nil || callerOwned[tv] || keep[tv] || closed[tv] {
				continue
			}
			closed[tv] = true
			_ = tv.Close()
		}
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
			closeOwned(nil)
			return nil, fmt.Errorf("constant value %d: %w", vid, err)
		}
		values[vid] = t
	}

	for _, n := range g.Nodes() {
		if err := ctx.Err(); err != nil {
			closeOwned(nil)
			return nil, err
		}
		if err := runEagerNode(ctx, g, n, values); err != nil {
			closeOwned(nil)
			return nil, err
		}
	}

	out := make(map[ValueID]*tensor.Tensor)
	keep := make(map[*tensor.Tensor]bool)
	for _, n := range g.Nodes() {
		if n.Op != OpOutput {
			continue
		}
		if len(n.Outputs) > 0 {
			if tv, ok := values[n.Outputs[0].ID]; ok {
				out[n.Outputs[0].ID] = tv
				keep[tv] = true
			}
		}
	}
	closeOwned(keep)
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
	case OpGather:
		if len(inTensors) != 2 || len(n.Outputs) != 1 {
			return fmt.Errorf("%w: gather node %d expects 2 inputs and 1 output", errs.ErrInvalidArgument, n.ID)
		}
		result, err := gatherRowsTensor(inTensors[0], inTensors[1])
		if err != nil {
			return fmt.Errorf("node %d (%s): %w", n.ID, n.Op, err)
		}
		values[n.Outputs[0].ID] = result
		return nil
	case OpAdd, OpSub, OpMul, OpDiv, OpRelu, OpSigmoid, OpTanh, OpExp, OpLog, OpSqrt, OpMatMul,
		OpSum, OpMean, OpSumAxes, OpMeanAxes, OpTranspose, OpReshape, OpConv2D, OpSoftmax, OpConcat, OpLayerNorm,
		"fused_add_relu", "fused_add_sigmoid", "fused_add_add", "fused_mul_add", "fused_mul_mul",
		"fused_elementwise_chain", "fused_sigmoid_mul", "fused_matmul_relu", "fused_layer_norm_matmul":
		// Fused ops memakai kernel reference tereksekusi yang sama dengan
		// jalur compiled (satu dispatch, tanpa dekomposisi eager).
		return runEagerCompute(ctx, n, inTensors, values)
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
	spec := kernelSpecFromNode(n, outInfo.DType, tensor.LayoutContiguous)
	if err := runComputeOnRegistry(ctx, registry, spec, ins, out); err != nil {
		_ = out.Close()
		return fmt.Errorf("node %d (%s): %w", n.ID, n.Op, err)
	}
	values[outInfo.ID] = out
	return nil
}

func runComputeOnRegistry(ctx context.Context, registry *compute.Registry, spec compute.KernelSpec, ins []*tensor.Tensor, out *tensor.Tensor) error {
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
	spec.DType = outArg.Metadata.DType()
	call := compute.Invocation{Inputs: inArgs, Outputs: []compute.Argument{outArg}}
	if err := ValidateKernelArguments(spec, call); err != nil {
		return err
	}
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
	// Reuse slot adalah optimasi murni: kegagalan memory planning berarti
	// eksekusi berjalan tanpa reuse (alokasi segar per step), bukan error
	// baru bagi pemanggil.
	if memPlan, memErr := NewMemoryPlan(g, plan); memErr == nil {
		if _, withErr := exec.WithMemoryPlan(memPlan); withErr != nil {
			_ = exec.Close()
			return nil, withErr
		}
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
	// Melepas template slot pool bila reuse aktif; handle output yang
	// diserahkan punya retain sendiri dan tidak terpengaruh.
	_ = exec.Close()
	return outs, nil
}

// RunCPUWithEagerFallback tries compiled CPU execution and falls back to eager
// execution when the graph/operator cannot be compiled by the current CPU
// lowering path. The boolean result is true exactly when the eager path was
// taken: on eager success outputs are the eager results; on eager failure
// outputs are nil and the error wraps both failures. It is false when the
// compiled path ran, and false with a non-nil error when compilation failed
// for a non-fallback reason (the eager path was not attempted).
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
