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
	// workspaceBudget adalah batas workspace per-invocation dalam byte;
	// nol berarti tanpa batas. Workspace adalah scratch internal kernel
	// yang hidup hanya selama satu panggilan Execute.
	workspaceBudget int64
}

// WithMaxWorkspaceBytes menetapkan batas workspace per-invocation dan
// mengembalikan executor yang sama untuk chaining. Step yang workspace
// rencananya melebihi batas ditolak sebelum dispatch.
func (e *CPUExecutor) WithMaxWorkspaceBytes(limit int64) *CPUExecutor {
	if e != nil {
		e.workspaceBudget = limit
	}
	return e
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
	case OpGather:
		return e.executeGather(step, inputs, outputs)
	case OpAdd, OpSub, OpMul, OpDiv, OpMatMul, OpRelu, OpSigmoid, OpTanh, OpExp, OpLog, OpSqrt,
		OpSum, OpMean, OpSumAxes, OpMeanAxes, OpTranspose, OpReshape, OpConv2D, OpSoftmax, OpConcat,
		"fused_add_relu", "fused_add_sigmoid", "fused_add_add", "fused_mul_add", "fused_mul_mul",
		"fused_elementwise_chain", "fused_matmul_relu":
		// Fused ops dispatch langsung ke kernel reference tereksekusi
		// (satu dispatch per step, tanpa tensor intermediate).
		return e.executeComputeOp(ctx, step, inputs, outputs)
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
		// Step tanpa input (mis. OpPlaceholder eksplisit) membawa nilai
		// yang di-seed pemanggil dengan kunci output value, sama seperti
		// jalur konstanta pada executeConstant.
		if len(step.Outputs) > 0 {
			if v, ok := inputs[step.Outputs[0]]; ok {
				for _, outID := range step.Outputs {
					outputs[outID] = v
				}
				return nil
			}
		}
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
	if err := e.validateProducedTensors(step, inTensors, outTensor); err != nil {
		_ = outTensor.Close()
		return fmt.Errorf("step %d (%s): %w", step.ID, step.Op, err)
	}
	if e.workspaceBudget > 0 && step.Metadata.WorkspaceBytes > e.workspaceBudget {
		_ = outTensor.Close()
		return fmt.Errorf("%w: step %d (%s) workspace %d bytes exceeds budget %d bytes", errs.ErrInvalidArgument, step.ID, step.Op, step.Metadata.WorkspaceBytes, e.workspaceBudget)
	}
	if err := e.runCompute(ctx, stepKernelSpec(step), step.Backend, inTensors, outTensor); err != nil {
		_ = outTensor.Close()
		return fmt.Errorf("step %d (%s): %w", step.ID, step.Op, err)
	}
	for _, outID := range step.Outputs {
		outputs[outID] = outTensor
	}
	return nil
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

// validateProducedTensors memeriksa metadata tensor terhadap plan sebelum
// dispatch. Hanya value terproduksi yang shape/dtype/layout-nya tercatat di
// plan yang dibandingkan di sini; input eksternal divalidasi melalui
// ValidateKernelArguments dan pemeriksaan Supports backend.
func (e *CPUExecutor) validateProducedTensors(step *ExecutionStep, ins []*tensor.Tensor, out *tensor.Tensor) error {
	for i, inID := range step.Inputs {
		info, ok := e.plan.values[inID]
		if !ok || info == nil {
			continue
		}
		meta, err := ins[i].Metadata()
		if err != nil {
			return fmt.Errorf("input %d: %w", i, err)
		}
		if meta.DType() != info.DType || !kernelDimsEqual(meta.Shape().Dims(), info.Shape) {
			return fmt.Errorf("%w: step %d input value %d tensor metadata does not match plan", errs.ErrInvalidArgument, step.ID, inID)
		}
	}
	if len(step.Outputs) == 0 {
		return nil
	}
	info, ok := e.plan.values[step.Outputs[0]]
	if !ok || info == nil {
		return nil
	}
	meta, err := out.Metadata()
	if err != nil {
		return fmt.Errorf("output: %w", err)
	}
	if meta.DType() != info.DType || !kernelDimsEqual(meta.Shape().Dims(), info.Shape) || meta.Layout() != info.Layout {
		return fmt.Errorf("%w: step %d output tensor metadata does not match plan value %d", errs.ErrInvalidArgument, step.ID, step.Outputs[0])
	}
	return nil
}

func kernelDimsEqual(a, b []int64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// stepKernelSpec mengembalikan KernelSpec plan untuk satu step, melengkapi
// field kosong dari op/label step agar step yang dibangun manual tetap
// dapat didispatch.
func stepKernelSpec(step *ExecutionStep) compute.KernelSpec {
	spec := step.Kernel
	if spec.Operation == "" {
		spec.Operation = string(step.Op)
	}
	if !spec.Layout.Valid() {
		spec.Layout = tensor.LayoutContiguous
	}
	return spec
}

func (e *CPUExecutor) buildKernelCall(spec compute.KernelSpec, ins []*tensor.Tensor, out *tensor.Tensor) (compute.KernelSpec, compute.Invocation, error) {
	inArgs := make([]compute.Argument, 0, len(ins))
	for i, in := range ins {
		arg, err := tensorArgument(in)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, fmt.Errorf("input %d: %w", i, err)
		}
		inArgs = append(inArgs, arg)
	}
	outArg, err := tensorArgument(out)
	if err != nil {
		return compute.KernelSpec{}, compute.Invocation{}, fmt.Errorf("output: %w", err)
	}
	spec.DType = outArg.Metadata.DType()
	call := compute.Invocation{Inputs: inArgs, Outputs: []compute.Argument{outArg}}
	return spec, call, nil
}

func (e *CPUExecutor) runCompute(ctx context.Context, spec compute.KernelSpec, preferred compute.BackendKind, ins []*tensor.Tensor, out *tensor.Tensor) error {
	spec, call, err := e.buildKernelCall(spec, ins, out)
	if err != nil {
		return err
	}
	// Validasi argumen dan storage offset sebelum dispatch apa pun.
	if err := ValidateKernelArguments(spec, call); err != nil {
		return err
	}
	// Backend pilihan selector plan dicoba lebih dulu; backend lain dalam
	// urutan precedence registry menjadi fallback deterministik bila
	// invokasi konkret tidak didukung backend pilihan.
	return e.registry.ExecuteWithBackendPreference(ctx, preferred, spec, call)
}

// ExplainStep mengembalikan keputusan dispatch registry untuk invokasi
// konkret satu step tanpa mengeksekusinya. Output tensor dialokasikan
// sementara dari metadata plan dan dilepas sebelum kembali. Keputusan
// memakai preferensi backend step yang sama dengan jalur eksekusi.
func (e *CPUExecutor) ExplainStep(step *ExecutionStep, inputs map[ValueID]any) (compute.DispatchDecision, error) {
	if e == nil || e.plan == nil || e.registry == nil {
		return compute.DispatchDecision{}, fmt.Errorf("%w: nil cpu executor", errs.ErrInvalidArgument)
	}
	if step == nil {
		return compute.DispatchDecision{}, fmt.Errorf("%w: nil step", errs.ErrInvalidArgument)
	}
	inTensors := make([]*tensor.Tensor, 0, len(step.Inputs))
	for _, inID := range step.Inputs {
		v, ok := inputs[inID]
		if !ok {
			return compute.DispatchDecision{}, fmt.Errorf("%w: step %d input %d not available", errs.ErrInvalidArgument, step.ID, inID)
		}
		t, ok := v.(*tensor.Tensor)
		if !ok {
			return compute.DispatchDecision{}, fmt.Errorf("%w: step %d input %d is not *tensor.Tensor", errs.ErrInvalidArgument, step.ID, inID)
		}
		inTensors = append(inTensors, t)
	}
	outTensor, err := e.allocOutput(step)
	if err != nil {
		return compute.DispatchDecision{}, err
	}
	defer outTensor.Close()
	if err := e.validateProducedTensors(step, inTensors, outTensor); err != nil {
		return compute.DispatchDecision{}, fmt.Errorf("step %d (%s): %w", step.ID, step.Op, err)
	}
	spec, call, err := e.buildKernelCall(stepKernelSpec(step), inTensors, outTensor)
	if err != nil {
		return compute.DispatchDecision{}, err
	}
	if err := ValidateKernelArguments(spec, call); err != nil {
		return compute.DispatchDecision{}, err
	}
	return e.registry.ExplainWithBackendPreference(step.Backend, spec, call)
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
		compute.OpSigmoid, compute.OpTanh, compute.OpSqrt,
		compute.OpSum, compute.OpMean, compute.OpSumAxes, compute.OpMeanAxes,
		compute.OpMatMul, compute.OpTranspose, compute.OpReshape, compute.OpConv2D, compute.OpSoftmax,
		compute.OpConcat:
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
