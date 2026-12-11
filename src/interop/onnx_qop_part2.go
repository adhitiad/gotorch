package interop

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/tensor"
)

// executeQLinearAdd mengeksekusi QLinearAdd (opset 10): penjumlahan dua
// tensor terkuantisasi yang didekuantisai, dijumlahkan, lalu dikuantisasi
// ulang. Skala wajib skalar float32; titik nol opsional skalar. Skala
// output default adalah a_scale + b_scale bila tidak dinyatakan.
func (e *ONNXExecutor) executeQLinearAdd(ctx context.Context, node *ONNXNode, inputs []*tensor.Tensor) error {
	if len(inputs) < 4 || inputs[0] == nil || inputs[1] == nil || inputs[2] == nil || inputs[3] == nil {
		return fmt.Errorf("%w: QLinearAdd membutuhkan input A, B, a_scale, dan b_scale", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	aValues, aType, err := qopReadIntValues(inputs[0], "QLinearAdd input A")
	if err != nil {
		return err
	}
	bValues, bType, err := qopReadIntValues(inputs[1], "QLinearAdd input B")
	if err != nil {
		return err
	}
	if aType != bType {
		return fmt.Errorf("%w: QLinearAdd input A dtype %s dan B dtype %s harus sama", errs.ErrInvalidArgument, aType, bType)
	}
	aScale, err := qopScalarFloat32(inputs[2], "QLinearAdd a_scale")
	if err != nil {
		return err
	}
	bScale, err := qopScalarFloat32(inputs[3], "QLinearAdd b_scale")
	if err != nil {
		return err
	}
	if aScale == 0 || bScale == 0 {
		return fmt.Errorf("%w: QLinearAdd a_scale dan b_scale harus non-nol", errs.ErrInvalidArgument)
	}

	var aZP, bZP, cZP int64
	outDtype := aType
	if len(inputs) >= 5 && inputs[4] != nil {
		aZP, err = qopScalarInt64(inputs[4], "QLinearAdd a_zero_point")
		if err != nil {
			return err
		}
	}
	if len(inputs) >= 6 && inputs[5] != nil {
		bZP, err = qopScalarInt64(inputs[5], "QLinearAdd b_zero_point")
		if err != nil {
			return err
		}
	}
	cScale := aScale + bScale
	if len(inputs) >= 7 && inputs[6] != nil {
		cScale, err = qopScalarFloat32(inputs[6], "QLinearAdd c_scale")
		if err != nil {
			return err
		}
	}
	if cScale == 0 {
		return fmt.Errorf("%w: QLinearAdd c_scale harus non-nol", errs.ErrInvalidArgument)
	}
	if len(inputs) >= 8 && inputs[7] != nil {
		cZP, err = qopScalarInt64(inputs[7], "QLinearAdd c_zero_point")
		if err != nil {
			return err
		}
		zpMeta, err := inputs[7].Metadata()
		if err != nil {
			return err
		}
		outDtype = zpMeta.DType()
	}

	aMeta, err := inputs[0].Metadata()
	if err != nil {
		return err
	}
	bMeta, err := inputs[1].Metadata()
	if err != nil {
		return err
	}
	aDims := aMeta.Shape().Dims()
	bDims := bMeta.Shape().Dims()
	aShape, err := shape.New(aDims...)
	if err != nil {
		return err
	}
	bShape, err := shape.New(bDims...)
	if err != nil {
		return err
	}
	outShape, err := tensor.BroadcastShapes(aShape, bShape)
	if err != nil {
		return err
	}
	outDims := outShape.Dims()
	if err := e.checkOutputElements(outDims); err != nil {
		return err
	}
	outNumel := 1
	for _, d := range outDims {
		outNumel *= int(d)
	}

	outIntValues := make([]int64, 0, outNumel)
	for i := 0; i < outNumel; i++ {
		aIdx := qopBroadcastIndex(i, outDims, aDims)
		bIdx := qopBroadcastIndex(i, outDims, bDims)
		sum := float64(aValues[aIdx]-aZP)*float64(aScale) + float64(bValues[bIdx]-bZP)*float64(bScale)
		q := int64(math.Round(sum/float64(cScale))) + cZP
		outIntValues = append(outIntValues, qopSaturate(q, outDtype))
	}

	out, err := e.allocateNamedOutput(node.Outputs[0], outDtype, outDims)
	if err != nil {
		return err
	}
	switch outDtype {
	case dtype.Int8:
		values := make([]int8, len(outIntValues))
		for i, v := range outIntValues {
			values[i] = int8(v)
		}
		if err := tensor.Write(out, values); err != nil {
			return err
		}
	case dtype.Uint8:
		values := make([]uint8, len(outIntValues))
		for i, v := range outIntValues {
			values[i] = uint8(v)
		}
		if err := tensor.Write(out, values); err != nil {
			return err
		}
	default:
		return fmt.Errorf("%w: QLinearAdd output dtype %s", errs.ErrUnsupportedDType, outDtype)
	}
	e.values[node.Outputs[0]] = out
	return nil
}
