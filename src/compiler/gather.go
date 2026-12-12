package compiler

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

// gatherRowsTensor menjalankan lookup baris embedding OpGather:
// table [vocab, dim] float32/float64 dan indices int64 berbentuk apa
// pun menghasilkan tensor berbentuk indices.shape ++ [dim] yang isinya
// salinan baris table[indices[i]] untuk setiap indeks. Indeks di luar
// rentang ditolak sebelum output dialokasikan.
func gatherRowsTensor(table *tensor.Tensor, indices *tensor.Tensor) (*tensor.Tensor, error) {
	if table == nil || indices == nil {
		return nil, fmt.Errorf("%w: gather table and indices are required", errs.ErrInvalidArgument)
	}
	tableMeta, err := table.Metadata()
	if err != nil {
		return nil, err
	}
	indicesMeta, err := indices.Metadata()
	if err != nil {
		return nil, err
	}
	tableDims := tableMeta.Shape().Dims()
	if len(tableDims) != 2 {
		return nil, fmt.Errorf("%w: gather table rank %d, want 2", errs.ErrInvalidShape, len(tableDims))
	}
	if indicesMeta.DType() != dtype.Int64 {
		return nil, fmt.Errorf("%w: gather indices dtype %s, want int64", errs.ErrUnsupportedDType, indicesMeta.DType())
	}
	indexValues, err := tensor.Read[int64](indices)
	if err != nil {
		return nil, err
	}
	vocabSize, rowDim := tableDims[0], tableDims[1]
	for _, index := range indexValues {
		if index < 0 || index >= vocabSize {
			return nil, fmt.Errorf("%w: gather index %d out of range [0,%d)", errs.ErrOutOfBounds, index, vocabSize)
		}
	}
	// Ukuran output diperiksa sebelum alokasi apa pun: len(indices)×rowDim
	// yang raksasa akan panic makeslice/OOM, bukan error yang dapat
	// dipulihkan pemanggil.
	if rowDim < 0 {
		return nil, fmt.Errorf("%w: gather row dim %d is negative", errs.ErrInvalidShape, rowDim)
	}
	if rowDim > 0 && int64(len(indexValues)) > math.MaxInt64/rowDim {
		return nil, fmt.Errorf("%w: gather output element count overflows", errs.ErrShapeOverflow)
	}
	if outNumel := int64(len(indexValues)) * rowDim; outNumel > 0 {
		elemSize, err := tableMeta.DType().Size()
		if err != nil {
			return nil, err
		}
		if elemSize > 0 && outNumel > storage.MaxAllocationBytes/elemSize {
			return nil, fmt.Errorf("%w: gather output %d elements exceeds allocation bound", errs.ErrResourceExhausted, outNumel)
		}
	}
	outDims := make([]int64, 0, len(indicesMeta.Shape().Dims())+1)
	outDims = append(outDims, indicesMeta.Shape().Dims()...)
	outDims = append(outDims, rowDim)
	switch tableMeta.DType() {
	case dtype.Float32:
		tableValues, err := tensor.Read[float32](table)
		if err != nil {
			return nil, err
		}
		outValues := make([]float32, 0, len(indexValues)*int(rowDim))
		for _, index := range indexValues {
			start := int(index) * int(rowDim)
			outValues = append(outValues, tableValues[start:start+int(rowDim)]...)
		}
		return tensor.From(outValues, outDims...)
	case dtype.Float64:
		tableValues, err := tensor.Read[float64](table)
		if err != nil {
			return nil, err
		}
		outValues := make([]float64, 0, len(indexValues)*int(rowDim))
		for _, index := range indexValues {
			start := int(index) * int(rowDim)
			outValues = append(outValues, tableValues[start:start+int(rowDim)]...)
		}
		return tensor.From(outValues, outDims...)
	default:
		return nil, fmt.Errorf("%w: gather table dtype %s, supported float32/float64 only", errs.ErrUnsupportedDType, tableMeta.DType())
	}
}

func (e *CPUExecutor) executeGather(step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error {
	if len(step.Inputs) != 2 || len(step.Outputs) != 1 {
		return fmt.Errorf("%w: gather step %d expects 2 inputs and 1 output", errs.ErrInvalidArgument, step.ID)
	}
	inTensors := make([]*tensor.Tensor, 0, 2)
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
	result, err := gatherRowsTensor(inTensors[0], inTensors[1])
	if err != nil {
		return fmt.Errorf("step %d (%s): %w", step.ID, step.Op, err)
	}
	if err := e.validateProducedTensors(step, inTensors, result); err != nil {
		_ = result.Close()
		return fmt.Errorf("step %d (%s): %w", step.ID, step.Op, err)
	}
	outputs[step.Outputs[0]] = result
	return nil
}
