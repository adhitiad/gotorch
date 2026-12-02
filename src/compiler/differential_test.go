package compiler

import (
	"context"
	"fmt"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// referenceExecutor implements Executor using pure Go computation. It reads
// input tensors, computes the operation, and stores output tensors internally
// so they can be retrieved after Run completes. This exercises the compiled
// graph execution pipeline for differential testing against an eager reference.
type referenceExecutor struct {
	outputs map[ValueID]*tensor.Tensor
}

func newReferenceExecutor() *referenceExecutor {
	return &referenceExecutor{outputs: make(map[ValueID]*tensor.Tensor)}
}

func (e *referenceExecutor) Execute(ctx context.Context, step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	// Read all inputs as []float32.
	var inputVals [][]float32
	var inputShapes [][]int64
	for _, inID := range step.Inputs {
		t, ok := inputs[inID].(*tensor.Tensor)
		if !ok {
			return fmt.Errorf("%w: step %d input %d is not *tensor.Tensor", errs.ErrInvalidArgument, step.ID, inID)
		}
		vals, err := tensor.Read[float32](t)
		if err != nil {
			return fmt.Errorf("%w: step %d input %d: %w", errs.ErrInvalidArgument, step.ID, inID, err)
		}
		meta, err := t.Metadata()
		if err != nil {
			return fmt.Errorf("%w: step %d input %d metadata: %w", errs.ErrInvalidArgument, step.ID, inID, err)
		}
		dims := meta.Shape().Dims()
		inputVals = append(inputVals, vals)
		inputShapes = append(inputShapes, dims)
	}

	// Compute based on operation.
	var result []float32
	var outShape []int64
	switch step.Op {
	case OpAdd:
		if len(inputVals) != 2 {
			return fmt.Errorf("%w: step %d op %q expects 2 inputs, got %d", errs.ErrInvalidArgument, step.ID, step.Op, len(inputVals))
		}
		result = eagerAdd(inputVals[0], inputVals[1])
		outShape = inputShapes[0]
	case OpMul:
		if len(inputVals) != 2 {
			return fmt.Errorf("%w: step %d op %q expects 2 inputs, got %d", errs.ErrInvalidArgument, step.ID, step.Op, len(inputVals))
		}
		result = eagerMul(inputVals[0], inputVals[1])
		outShape = inputShapes[0]
	case OpRelu:
		if len(inputVals) != 1 {
			return fmt.Errorf("%w: step %d op %q expects 1 input, got %d", errs.ErrInvalidArgument, step.ID, step.Op, len(inputVals))
		}
		result = eagerRelu(inputVals[0])
		outShape = inputShapes[0]
	case OpMatMul:
		if len(inputVals) != 2 {
			return fmt.Errorf("%w: step %d op %q expects 2 inputs, got %d", errs.ErrInvalidArgument, step.ID, step.Op, len(inputVals))
		}
		if len(inputShapes[0]) < 2 || len(inputShapes[1]) < 2 {
			return fmt.Errorf("%w: step %d op %q inputs must have rank >= 2", errs.ErrInvalidArgument, step.ID, step.Op)
		}
		aRows := inputShapes[0][len(inputShapes[0])-2]
		aCols := inputShapes[0][len(inputShapes[0])-1]
		bCols := inputShapes[1][len(inputShapes[1])-1]
		result = eagerMatMul(inputVals[0], inputVals[1], int(aRows), int(aCols), int(bCols))
		outShape = make([]int64, len(inputShapes[0]))
		copy(outShape, inputShapes[0])
		outShape[len(outShape)-1] = bCols
	case OpPlaceholder, OpConstant, OpOutput:
		if len(inputVals) == 0 {
			return fmt.Errorf("%w: step %d op %q has no inputs", errs.ErrInvalidArgument, step.ID, step.Op)
		}
		result = inputVals[0]
		outShape = inputShapes[0]
	case "fused_add_relu":
		if len(inputVals) != 2 {
			return fmt.Errorf("%w: step %d op %q expects 2 inputs, got %d", errs.ErrInvalidArgument, step.ID, step.Op, len(inputVals))
		}
		addResult := eagerAdd(inputVals[0], inputVals[1])
		result = eagerRelu(addResult)
		outShape = inputShapes[0]
	case "fused_mul_add":
		if len(inputVals) != 3 {
			return fmt.Errorf("%w: step %d op %q expects 3 inputs, got %d", errs.ErrInvalidArgument, step.ID, step.Op, len(inputVals))
		}
		mulResult := eagerMul(inputVals[0], inputVals[1])
		result = eagerAdd(mulResult, inputVals[2])
		outShape = inputShapes[0]
	case "fused_add_add":
		if len(inputVals) != 3 {
			return fmt.Errorf("%w: step %d op %q expects 3 inputs, got %d", errs.ErrInvalidArgument, step.ID, step.Op, len(inputVals))
		}
		addResult := eagerAdd(inputVals[0], inputVals[1])
		result = eagerAdd(addResult, inputVals[2])
		outShape = inputShapes[0]
	case "fused_mul_mul":
		if len(inputVals) != 3 {
			return fmt.Errorf("%w: step %d op %q expects 3 inputs, got %d", errs.ErrInvalidArgument, step.ID, step.Op, len(inputVals))
		}
		mulResult := eagerMul(inputVals[0], inputVals[1])
		result = eagerMul(mulResult, inputVals[2])
		outShape = inputShapes[0]
	case OpType(FusedMatMulRelu):
		if len(inputVals) != 2 {
			return fmt.Errorf("%w: step %d op %q expects 2 inputs, got %d", errs.ErrInvalidArgument, step.ID, step.Op, len(inputVals))
		}
		if len(inputShapes[0]) < 2 || len(inputShapes[1]) < 2 {
			return fmt.Errorf("%w: step %d op %q inputs must have rank >= 2", errs.ErrInvalidArgument, step.ID, step.Op)
		}
		aRows := inputShapes[0][len(inputShapes[0])-2]
		aCols := inputShapes[0][len(inputShapes[0])-1]
		bCols := inputShapes[1][len(inputShapes[1])-1]
		matMulResult := eagerMatMul(inputVals[0], inputVals[1], int(aRows), int(aCols), int(bCols))
		result = eagerRelu(matMulResult)
		outShape = make([]int64, len(inputShapes[0]))
		copy(outShape, inputShapes[0])
		outShape[len(outShape)-1] = bCols
	case OpType(FusedElementwiseChain):
		if len(inputVals) != 3 {
			return fmt.Errorf("%w: step %d op %q expects 3 inputs, got %d", errs.ErrInvalidArgument, step.ID, step.Op, len(inputVals))
		}
		// Elementwise chain: (a + b) * c
		addResult := eagerAdd(inputVals[0], inputVals[1])
		result = eagerMul(addResult, inputVals[2])
		outShape = inputShapes[0]
	default:
		return fmt.Errorf("%w: step %d unknown op %q", errs.ErrInvalidArgument, step.ID, step.Op)
	}

	if err := ctx.Err(); err != nil {
		return err
	}

	// Create output tensor.
	outTensor, err := tensor.From[float32](result, outShape...)
	if err != nil {
		return fmt.Errorf("%w: step %d create output: %w", errs.ErrInvalidArgument, step.ID, err)
	}
	for _, outID := range step.Outputs {
		e.outputs[outID] = outTensor
		outputs[outID] = outTensor
	}
	return nil
}

// Output returns the computed output tensor for the given value ID, if any.
func (e *referenceExecutor) Output(id ValueID) (*tensor.Tensor, bool) {
	t, ok := e.outputs[id]
	return t, ok
}

// eagerAdd computes element-wise addition of two float32 slices.
func eagerAdd(a, b []float32) []float32 {
	result := make([]float32, len(a))
	for i := range a {
		result[i] = a[i] + b[i]
	}
	return result
}

// eagerMul computes element-wise multiplication of two float32 slices.
func eagerMul(a, b []float32) []float32 {
	result := make([]float32, len(a))
	for i := range a {
		result[i] = a[i] * b[i]
	}
	return result
}

// eagerRelu computes ReLU (max(x, 0)) element-wise on a float32 slice.
func eagerRelu(a []float32) []float32 {
	result := make([]float32, len(a))
	for i := range a {
		if a[i] > 0 {
			result[i] = a[i]
		}
	}
	return result
}

// eagerMatMul computes matrix multiplication: A (aRows x aCols) @ B (aCols x bCols).
func eagerMatMul(a, b []float32, aRows, aCols, bCols int) []float32 {
	result := make([]float32, aRows*bCols)
	for i := 0; i < aRows; i++ {
		for j := 0; j < bCols; j++ {
			var sum float32
			for k := 0; k < aCols; k++ {
				sum += a[i*aCols+k] * b[k*bCols+j]
			}
			result[i*bCols+j] = sum
		}
	}
	return result
}

// approxEqual reports whether two float32 values are approximately equal
// within relative and absolute tolerance.
func approxEqual(a, b float32) bool {
	if a == b {
		return true
	}
	absDiff := math.Abs(float64(a - b))
	absA := math.Abs(float64(a))
	absB := math.Abs(float64(b))
	absTol := 1e-5
	relTol := 1e-4
	return absDiff <= absTol || absDiff <= relTol*(absA+absB)
}

// compareTensors reports whether two tensors have approximately equal values.
func compareTensors(t *testing.T, a, b *tensor.Tensor, label string) bool {
	t.Helper()
	aVals, err := tensor.Read[float32](a)
	if err != nil {
		t.Fatalf("%s: read tensor a: %v", label, err)
	}
	bVals, err := tensor.Read[float32](b)
	if err != nil {
		t.Fatalf("%s: read tensor b: %v", label, err)
	}
	if len(aVals) != len(bVals) {
		t.Fatalf("%s: length mismatch: %d vs %d", label, len(aVals), len(bVals))
	}
	for i := range aVals {
		if !approxEqual(aVals[i], bVals[i]) {
			t.Fatalf("%s: mismatch at index %d: %v vs %v", label, i, aVals[i], bVals[i])
		}
	}
	return true
}

// closeAll closes all provided tensors, logging any errors.
func closeAll(t *testing.T, tensors ...*tensor.Tensor) {
	t.Helper()
	for _, ts := range tensors {
		if ts != nil {
			if err := ts.Close(); err != nil {
				t.Logf("close tensor: %v", err)
			}
		}
	}
}
