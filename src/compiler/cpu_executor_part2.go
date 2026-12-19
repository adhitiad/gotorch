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
	outTensor, err := e.allocDispatchOutput(step)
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
		compute.OpConcat, compute.OpLayerNorm, compute.OpFusedLayerNormMatMul:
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
