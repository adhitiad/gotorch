package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/errs"
)

func (l *onnxLowerer) lowerConv(node *ONNXNode) error {
	params, err := resolveONNXConvParams(node)
	if err != nil {
		return err
	}
	inputs, err := l.resolveInputs(node)
	if err != nil {
		return err
	}
	if len(inputs) < 2 || inputs[0] == nil || inputs[1] == nil {
		return fmt.Errorf("%w: Conv membutuhkan input X dan W", errs.ErrInvalidArgument)
	}
	xVal, wVal := inputs[0], inputs[1]
	if xVal.DType != wVal.DType {
		return fmt.Errorf("%w: Conv input dtypes %s dan %s tidak cocok", errs.ErrUnsupportedDType, xVal.DType, wVal.DType)
	}
	if kernelShape, present := attributeIntsValue(node, "kernel_shape"); present && len(wVal.Shape) == 4 {
		if kernelShape[0] != wVal.Shape[2] || kernelShape[1] != wVal.Shape[3] {
			return fmt.Errorf("%w: Conv kernel_shape %v tidak cocok dengan bobot %v", errs.ErrInvalidArgument, kernelShape, wVal.Shape)
		}
	}
	outDims, err := onnxConvOutputDims(xVal.Shape, wVal.Shape, params)
	if err != nil {
		return err
	}
	attrs := compiler.NodeAttrs{
		compiler.AttrStride:   []int{int(params.stride[0]), int(params.stride[1])},
		compiler.AttrPadding:  []int{int(params.padding[0]), int(params.padding[1])},
		compiler.AttrDilation: []int{int(params.dilation[0]), int(params.dilation[1])},
		compiler.AttrGroups:   int(params.group),
	}
	convOut, err := l.newOutput(*node, compiler.OpConv2D, attrs, []*compiler.Value{xVal, wVal}, xVal.DType, outDims)
	if err != nil {
		return err
	}
	if len(inputs) >= 3 && inputs[2] != nil {
		biasVal := inputs[2]
		if len(biasVal.Shape) != 1 || biasVal.Shape[0] != outDims[1] {
			return fmt.Errorf("%w: Conv bias shape %v tidak cocok dengan channel output %d", errs.ErrInvalidArgument, biasVal.Shape, outDims[1])
		}
		if biasVal.DType != xVal.DType {
			return fmt.Errorf("%w: Conv bias dtype %s tidak cocok dengan output %s", errs.ErrUnsupportedDType, biasVal.DType, xVal.DType)
		}
		// Bias [M] dibroadcast compiler dari belakang akan salah sejajar
		// pada output NCHW; materialisasikan sebagai konstanta
		// [1,M,1,1] bersumber dari nilai initializer yang sama.
		biasInit, present := l.initializer(node.Inputs[2])
		if !present {
			return fmt.Errorf("%w: Conv bias input %q bukan initializer untuk lowering", errs.ErrUnsupportedOperation, node.Inputs[2])
		}
		biasValues, _, err := loweringFloat64Values(biasInit)
		if err != nil {
			return err
		}
		reshapedBias, err := l.addConstantWithShape(xVal.DType, []int64{1, outDims[1], 1, 1}, biasValues)
		if err != nil {
			return err
		}
		addNode, err := l.graph.AddNode(compiler.OpAdd, convOut, reshapedBias)
		if err != nil {
			return err
		}
		added := addNode.Outputs[0]
		added.DType = xVal.DType
		added.Shape = append([]int64(nil), outDims...)
		l.recordOutputs(*node, added)
	}
	return nil
}
