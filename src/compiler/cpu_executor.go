package compiler

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// CPUExecutor executes compiled graph steps on CPU backends through the compute
// registry. It supports the compiler op set that maps to implemented CPU compute
// kernels and handles graph marker/fused ops explicitly.
//
// The executor is safe for sequential use by one ExecutionEngine.Run call. It
// does not retain tensor values after Execute returns beyond writing outputs.
type CPUExecutor struct {
	plan      *ExecutionPlan
	registry  *compute.Registry
	constants map[ValueID]*tensor.Tensor
}

// NewCPUExecutor creates an executor that dispatches to backends registered in
// registry. The plan provides output metadata needed to allocate result tensors.
func NewCPUExecutor(plan *ExecutionPlan, registry *compute.Registry) (*CPUExecutor, error) {
	if plan == nil || registry == nil {
		return nil, fmt.Errorf("%w: plan and registry are required", errs.ErrInvalidArgument)
	}
	return &CPUExecutor{plan: plan, registry: registry, constants: make(map[ValueID]*tensor.Tensor)}, nil
}

// NewDefaultCPUExecutor creates an executor backed by the default CPU registry.
func NewDefaultCPUExecutor(plan *ExecutionPlan) (*CPUExecutor, error) {
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		return nil, err
	}
	return NewCPUExecutor(plan, registry)
}

// LoadConstants seeds constant tensors from a graph. It is optional when
// constant values are provided via ExecutionEngine.SetInputValue.
func (e *CPUExecutor) LoadConstants(g *Graph) error {
	if e == nil {
		return fmt.Errorf("%w: nil cpu executor", errs.ErrInvalidArgument)
	}
	if g == nil {
		return fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if e.constants == nil {
		e.constants = make(map[ValueID]*tensor.Tensor)
	}
	for _, vid := range g.SortedValueIDs() {
		data, ok := g.GetConstantValue(vid)
		if !ok {
			continue
		}
		v, ok := g.Value(vid)
		if !ok {
			return fmt.Errorf("%w: constant value %d not found", errs.ErrValueNotFound, vid)
		}
		// Constants are stored as []float64; convert to the target dtype.
		t, err := constantTensor(v.DType, v.Shape, data)
		if err != nil {
			return fmt.Errorf("constant value %d: %w", vid, err)
		}
		e.constants[vid] = t
	}
	return nil
}

// Close releases constant tensors loaded by LoadConstants.
func (e *CPUExecutor) Close() error {
	if e == nil || e.constants == nil {
		return nil
	}
	var firstErr error
	for id, t := range e.constants {
		if t == nil {
			continue
		}
		if err := t.Close(); err != nil && firstErr == nil {
			firstErr = fmt.Errorf("close constant %d: %w", id, err)
		}
		delete(e.constants, id)
	}
	return firstErr
}

func (e *CPUExecutor) Execute(ctx context.Context, step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error {
	if e == nil || e.plan == nil || e.registry == nil {
		return fmt.Errorf("%w: nil cpu executor", errs.ErrInvalidArgument)
	}
	if step == nil {
		return fmt.Errorf("%w: nil step", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}

	switch step.Op {
	case OpConstant:
		return e.executeConstant(step, inputs, outputs)
	case OpPlaceholder, OpOutput:
		return e.executePassthrough(step, inputs, outputs)
	case OpAdd, OpMul, OpMatMul, OpRelu:
		return e.executeComputeOp(ctx, step, inputs, outputs)
	case "fused_add_relu":
		return e.executeFusedAddRelu(ctx, step, inputs, outputs)
	case "fused_mul_add", "fused_add_add", "fused_mul_mul":
		return e.executeFusedElementwise3(ctx, step, inputs, outputs)
	case "fused_matmul_relu":
		return e.executeFusedMatMulRelu(ctx, step, inputs, outputs)
	default:
		// Fallback for any other compute-supported op name.
		if isComputeOp(string(step.Op)) {
			return e.executeComputeOp(ctx, step, inputs, outputs)
		}
		return fmt.Errorf("%w: cpu executor does not support op %q", errs.ErrUnsupportedOperation, step.Op)
	}
}

func (e *CPUExecutor) executeConstant(step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error {
	// Constant may be provided as seeded input, or from loaded graph constants.
	if len(step.Inputs) > 0 {
		return e.executePassthrough(step, inputs, outputs)
	}
	if len(step.Outputs) == 0 {
		return fmt.Errorf("%w: constant step %d has no outputs", errs.ErrInvalidArgument, step.ID)
	}
	if v, ok := inputs[step.Outputs[0]]; ok {
		for _, outID := range step.Outputs {
			outputs[outID] = v
		}
		return nil
	}
	if e.constants != nil {
		if t, ok := e.constants[step.Outputs[0]]; ok {
			for _, outID := range step.Outputs {
				outputs[outID] = t
			}
			return nil
		}
	}
	return fmt.Errorf("%w: constant value for step %d output %d not provided", errs.ErrInvalidArgument, step.ID, step.Outputs[0])
}

func (e *CPUExecutor) executePassthrough(step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error {
	if len(step.Inputs) == 0 {
		return fmt.Errorf("%w: step %d (%s) has no inputs", errs.ErrInvalidArgument, step.ID, step.Op)
	}
	v, ok := inputs[step.Inputs[0]]
	if !ok {
		return fmt.Errorf("%w: step %d input %d not available", errs.ErrInvalidArgument, step.ID, step.Inputs[0])
	}
	for _, outID := range step.Outputs {
		outputs[outID] = v
	}
	return nil
}

func (e *CPUExecutor) executeComputeOp(ctx context.Context, step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error {
	inTensors := make([]*tensor.Tensor, 0, len(step.Inputs))
	for _, inID := range step.Inputs {
		v, ok := inputs[inID]
		if !ok {
			return fmt.Errorf("%w: step %d input %d not available", errs.ErrInvalidArgument, step.ID, inID)
		}
		t, ok := v.(*tensor.Tensor)
		if !ok {
			return fmt.Errorf("%w: step %d input %d is not *tensor.Tensor", errs.ErrInvalidArgument, step.ID, inID)
		}
		inTensors = append(inTensors, t)
	}
	outTensor, err := e.allocOutput(step)
	if err != nil {
		return err
	}
	if err := e.runCompute(ctx, string(step.Op), inTensors, outTensor); err != nil {
		_ = outTensor.Close()
		return fmt.Errorf("step %d (%s): %w", step.ID, step.Op, err)
	}
	for _, outID := range step.Outputs {
		outputs[outID] = outTensor
	}
	return nil
}

func (e *CPUExecutor) executeFusedAddRelu(ctx context.Context, step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error {
	if len(step.Inputs) != 2 {
		return fmt.Errorf("%w: step %d (%s) expects 2 inputs", errs.ErrInvalidArgument, step.ID, step.Op)
	}
	a, b, err := e.twoInputs(step, inputs)
	if err != nil {
		return err
	}
	tmp, err := e.allocLike(step.Outputs[0])
	if err != nil {
		return err
	}
	defer tmp.Close()
	if err := e.runCompute(ctx, compute.OpAdd, []*tensor.Tensor{a, b}, tmp); err != nil {
		return fmt.Errorf("step %d (%s) add: %w", step.ID, step.Op, err)
	}
	out, err := e.allocOutput(step)
	if err != nil {
		return err
	}
	if err := e.runCompute(ctx, compute.OpReLU, []*tensor.Tensor{tmp}, out); err != nil {
		_ = out.Close()
		return fmt.Errorf("step %d (%s) relu: %w", step.ID, step.Op, err)
	}
	for _, outID := range step.Outputs {
		outputs[outID] = out
	}
	return nil
}

func (e *CPUExecutor) executeFusedMatMulRelu(ctx context.Context, step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error {
	if len(step.Inputs) != 2 {
		return fmt.Errorf("%w: step %d (%s) expects 2 inputs", errs.ErrInvalidArgument, step.ID, step.Op)
	}
	a, b, err := e.twoInputs(step, inputs)
	if err != nil {
		return err
	}
	tmp, err := e.allocLike(step.Outputs[0])
	if err != nil {
		return err
	}
	defer tmp.Close()
	if err := e.runCompute(ctx, compute.OpMatMul, []*tensor.Tensor{a, b}, tmp); err != nil {
		return fmt.Errorf("step %d (%s) matmul: %w", step.ID, step.Op, err)
	}
	out, err := e.allocOutput(step)
	if err != nil {
		return err
	}
	if err := e.runCompute(ctx, compute.OpReLU, []*tensor.Tensor{tmp}, out); err != nil {
		_ = out.Close()
		return fmt.Errorf("step %d (%s) relu: %w", step.ID, step.Op, err)
	}
	for _, outID := range step.Outputs {
		outputs[outID] = out
	}
	return nil
}

func (e *CPUExecutor) executeFusedElementwise3(ctx context.Context, step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error {
	if len(step.Inputs) != 3 {
		return fmt.Errorf("%w: step %d (%s) expects 3 inputs", errs.ErrInvalidArgument, step.ID, step.Op)
	}
	vals := make([]*tensor.Tensor, 3)
	for i, inID := range step.Inputs {
		v, ok := inputs[inID]
		if !ok {
			return fmt.Errorf("%w: step %d input %d not available", errs.ErrInvalidArgument, step.ID, inID)
		}
		t, ok := v.(*tensor.Tensor)
		if !ok {
			return fmt.Errorf("%w: step %d input %d is not *tensor.Tensor", errs.ErrInvalidArgument, step.ID, inID)
		}
		vals[i] = t
	}
	var op1, op2 string
	switch step.Op {
	case "fused_mul_add":
		op1, op2 = compute.OpMul, compute.OpAdd
	case "fused_add_add":
		op1, op2 = compute.OpAdd, compute.OpAdd
	case "fused_mul_mul":
		op1, op2 = compute.OpMul, compute.OpMul
	default:
		return fmt.Errorf("%w: unsupported fused op %q", errs.ErrUnsupportedOperation, step.Op)
	}
	tmp, err := e.allocLike(step.Outputs[0])
	if err != nil {
		return err
	}
	defer tmp.Close()
	if err := e.runCompute(ctx, op1, []*tensor.Tensor{vals[0], vals[1]}, tmp); err != nil {
		return fmt.Errorf("step %d (%s) first: %w", step.ID, step.Op, err)
	}
	out, err := e.allocOutput(step)
	if err != nil {
		return err
	}
	if err := e.runCompute(ctx, op2, []*tensor.Tensor{tmp, vals[2]}, out); err != nil {
		_ = out.Close()
		return fmt.Errorf("step %d (%s) second: %w", step.ID, step.Op, err)
	}
	for _, outID := range step.Outputs {
		outputs[outID] = out
	}
	return nil
}

func (e *CPUExecutor) twoInputs(step *ExecutionStep, inputs map[ValueID]any) (*tensor.Tensor, *tensor.Tensor, error) {
	if len(step.Inputs) != 2 {
		return nil, nil, fmt.Errorf("%w: step %d (%s) expects 2 inputs", errs.ErrInvalidArgument, step.ID, step.Op)
	}
	a, ok := inputs[step.Inputs[0]].(*tensor.Tensor)
	if !ok {
		return nil, nil, fmt.Errorf("%w: step %d input %d is not *tensor.Tensor", errs.ErrInvalidArgument, step.ID, step.Inputs[0])
	}
	b, ok := inputs[step.Inputs[1]].(*tensor.Tensor)
	if !ok {
		return nil, nil, fmt.Errorf("%w: step %d input %d is not *tensor.Tensor", errs.ErrInvalidArgument, step.ID, step.Inputs[1])
	}
	return a, b, nil
}

func (e *CPUExecutor) allocOutput(step *ExecutionStep) (*tensor.Tensor, error) {
	if len(step.Outputs) == 0 {
		return nil, fmt.Errorf("%w: step %d has no outputs", errs.ErrInvalidArgument, step.ID)
	}
	return e.allocLike(step.Outputs[0])
}

func (e *CPUExecutor) allocLike(id ValueID) (*tensor.Tensor, error) {
	info, ok := e.plan.values[id]
	if !ok || info == nil {
		return nil, fmt.Errorf("%w: output value %d not found in plan", errs.ErrInvalidArgument, id)
	}
	t, err := tensor.NewTensor(info.DType, info.Shape...)
	if err != nil {
		return nil, fmt.Errorf("alloc output value %d: %w", id, err)
	}
	return t, nil
}

func (e *CPUExecutor) runCompute(ctx context.Context, op string, ins []*tensor.Tensor, out *tensor.Tensor) error {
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
	return e.registry.Execute(ctx, spec, call)
}

func tensorArgument(t *tensor.Tensor) (compute.Argument, error) {
	meta, err := t.Metadata()
	if err != nil {
		return compute.Argument{}, err
	}
	st, offset, err := t.Storage()
	if err != nil {
		return compute.Argument{}, err
	}
	if st == nil {
		return compute.Argument{}, fmt.Errorf("%w: nil storage", errs.ErrInvalidState)
	}
	_ = storage.Storage(st)
	return compute.Argument{Metadata: meta, Storage: st, Offset: offset}, nil
}

func isComputeOp(op string) bool {
	switch op {
	case compute.OpAdd, compute.OpSub, compute.OpMul, compute.OpDiv,
		compute.OpNeg, compute.OpExp, compute.OpLog, compute.OpReLU,
		compute.OpSum, compute.OpMean, compute.OpMatMul:
		return true
	default:
		return false
	}
}

func constantTensor(dt dtype.DType, shape []int64, data []float64) (*tensor.Tensor, error) {
	switch dt {
	case dtype.Float32:
		values := make([]float32, len(data))
		for i, v := range data {
			values[i] = float32(v)
		}
		return tensor.From[float32](values, shape...)
	case dtype.Float64:
		return tensor.From[float64](append([]float64(nil), data...), shape...)
	default:
		return nil, fmt.Errorf("%w: constant tensor dtype %v not supported by CPU executor", errs.ErrUnsupportedDType, dt)
	}
}
