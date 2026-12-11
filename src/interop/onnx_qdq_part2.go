package interop

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// executeDequantizeLinear mengeksekusi DequantizeLinear: input int8/uint8,
// output float32.
func (e *ONNXExecutor) executeDequantizeLinear(ctx context.Context, node *ONNXNode, inputs []*tensor.Tensor, inputNames []string) error {
	if len(inputs) < 2 {
		return fmt.Errorf("%w: DequantizeLinear membutuhkan input x dan scale", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}

	x := inputs[0]
	scale := inputs[1]
	var zeroPoint *tensor.Tensor
	if len(inputs) >= 3 && inputs[2] != nil {
		zeroPoint = inputs[2]
	}

	xMeta, err := x.Metadata()
	if err != nil {
		return err
	}
	switch xMeta.DType() {
	case dtype.Int8, dtype.Uint8:
	default:
		return fmt.Errorf("%w: DequantizeLinear input x harus int8 atau uint8, dapat %s", errs.ErrUnsupportedDType, xMeta.DType())
	}
	scaleMeta, err := scale.Metadata()
	if err != nil {
		return err
	}
	if scaleMeta.DType() != dtype.Float32 {
		return fmt.Errorf("%w: DequantizeLinear scale harus float32, dapat %s", errs.ErrUnsupportedDType, scaleMeta.DType())
	}

	// Baca atribut axis (default 1).
	axis := int64(1)
	if attr, ok := node.Attributes[qdqAttrAxis]; ok {
		axis = attr.Int
	}
	if axis < 0 {
		return fmt.Errorf("%w: DequantizeLinear axis %d tidak boleh negatif", errs.ErrInvalidArgument, axis)
	}

	outDtype := dtype.Float32

	// Baca nilai.
	xNumel := 1
	for _, d := range xMeta.Shape().Dims() {
		xNumel *= int(d)
	}

	var xIntValues []int64
	switch xMeta.DType() {
	case dtype.Int8:
		xRaw, err := tensor.Read[int8](x)
		if err != nil {
			return err
		}
		xIntValues = make([]int64, len(xRaw))
		for i, v := range xRaw {
			xIntValues[i] = int64(v)
		}
	case dtype.Uint8:
		xRaw, err := tensor.Read[uint8](x)
		if err != nil {
			return err
		}
		xIntValues = make([]int64, len(xRaw))
		for i, v := range xRaw {
			xIntValues[i] = int64(v)
		}
	}
	scaleValues, err := tensor.Read[float32](scale)
	if err != nil {
		return err
	}

	var zpValues []int64
	if zeroPoint != nil {
		zpMeta, err := zeroPoint.Metadata()
		if err != nil {
			return err
		}
		switch zpMeta.DType() {
		case dtype.Int8:
			zpRaw, err := tensor.Read[int8](zeroPoint)
			if err != nil {
				return err
			}
			zpValues = make([]int64, len(zpRaw))
			for i, v := range zpRaw {
				zpValues[i] = int64(v)
			}
		case dtype.Uint8:
			zpRaw, err := tensor.Read[uint8](zeroPoint)
			if err != nil {
				return err
			}
			zpValues = make([]int64, len(zpRaw))
			for i, v := range zpRaw {
				zpValues[i] = int64(v)
			}
		default:
			return fmt.Errorf("%w: DequantizeLinear zero_point harus int8 atau uint8, dapat %s", errs.ErrUnsupportedDType, zpMeta.DType())
		}
	}

	xDims := xMeta.Shape().Dims()

	// Validasi skala: skalar atau 1-D sepanjang dimensi axis.
	if len(scaleValues) == 0 {
		return fmt.Errorf("%w: DequantizeLinear skala kosong", errs.ErrInvalidArgument)
	}
	scaleNumel := 1
	for _, d := range scaleMeta.Shape().Dims() {
		scaleNumel *= int(d)
	}
	if scaleNumel != 1 {
		if axis < 0 || axis >= int64(len(xDims)) {
			return fmt.Errorf("%w: DequantizeLinear axis %d di luar rentang rank %d", errs.ErrInvalidArgument, axis, len(xDims))
		}
		if scaleNumel != int(xDims[axis]) {
			return fmt.Errorf("%w: DequantizeLinear skala %d elemen tidak cocok dengan dimensi axis %d (%d)", errs.ErrInvalidArgument, scaleNumel, axis, xDims[axis])
		}
	}

	// Validasi zero_point: skalar atau 1-D sepanjang dimensi axis.
	var zpNumel int
	if zeroPoint != nil {
		if len(zpValues) == 0 {
			return fmt.Errorf("%w: DequantizeLinear zero_point kosong", errs.ErrInvalidArgument)
		}
		zpMeta2, _ := zeroPoint.Metadata()
		zpNumel = 1
		for _, d := range zpMeta2.Shape().Dims() {
			zpNumel *= int(d)
		}
		if zpNumel != 1 {
			if axis < 0 || axis >= int64(len(xDims)) {
				return fmt.Errorf("%w: DequantizeLinear axis %d di luar rentang rank %d", errs.ErrInvalidArgument, axis, len(xDims))
			}
			if zpNumel != int(xDims[axis]) {
				return fmt.Errorf("%w: DequantizeLinear zero_point %d elemen tidak cocok dengan dimensi axis %d (%d)", errs.ErrInvalidArgument, zpNumel, axis, xDims[axis])
			}
		}
	}

	// Hitung output.
	outValues := make([]float32, xNumel)
	for i := 0; i < xNumel; i++ {
		axisIdx := i
		if scaleNumel > 1 || zpNumel > 1 {
			stride := 1
			for j := len(xDims) - 1; j > int(axis); j-- {
				stride *= int(xDims[j])
			}
			axisIdx = (i / stride) % int(xDims[axis])
		}
		s := scaleValues[0]
		if scaleNumel > 1 {
			s = scaleValues[axisIdx]
		}
		zp := int64(0)
		if zeroPoint != nil {
			zp = zpValues[0]
			if zpNumel > 1 {
				zp = zpValues[axisIdx]
			}
		}
		outValues[i] = float32(xIntValues[i]-zp) * s
	}

	// Tulis ke tensor output.
	outDims := make([]int64, len(xDims))
	copy(outDims, xDims)
	out, err := e.allocateNamedOutput(node.Outputs[0], outDtype, outDims)
	if err != nil {
		return err
	}
	if err := tensor.Write(out, outValues); err != nil {
		return err
	}

	e.values[node.Outputs[0]] = out
	return nil
}
