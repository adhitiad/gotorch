package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func (c *tfConverter) convertSoftmax(node tfNodeDef) error {
	inputs, err := c.dataInputs(node)
	if err != nil {
		return err
	}
	if len(inputs) != 1 {
		return fmt.Errorf("%w: operator %q membutuhkan satu input", errs.ErrInvalidArgument, node.Op)
	}
	axis := attrIntVal(node, "axis", -1)
	attrs := map[string]ONNXAttribute{"axis": {Name: "axis", Kind: ONNXAttributeInt, Int: axis}}
	outName := c.outputNameFor(node.Name)
	if err := c.emitNode(node, node.Op, inputs, attrs, outName); err != nil {
		return err
	}
	c.shapes[outName] = cloneDims(c.shapes[inputs[0]])
	c.dtypes[outName] = c.dtypes[inputs[0]]
	return nil
}

func (c *tfConverter) convertReshape(node tfNodeDef) error {
	if len(node.Inputs) < 2 {
		return fmt.Errorf("%w: Reshape membutuhkan input data dan shape", errs.ErrInvalidArgument)
	}
	_, port, control, err := tfTensorPort(node.Inputs[0])
	if err != nil || control || port != 0 {
		return fmt.Errorf("%w: Reshape input data tidak valid", errs.ErrInvalidArgument)
	}
	shapeBase, _, _, err := tfTensorPort(node.Inputs[1])
	if err != nil {
		return err
	}
	shapeTensor, isConst, err := c.constTensor(shapeBase)
	if err != nil {
		return err
	}
	if !isConst {
		return fmt.Errorf("%w: Reshape shape input %q harus konstanta initializer untuk konversi", errs.ErrUnsupportedOperation, node.Inputs[1])
	}
	shapeMeta, err := shapeTensor.Metadata()
	if err != nil {
		return err
	}
	if shapeMeta.DType() != dtype.Int64 {
		return fmt.Errorf("%w: Reshape shape input harus int64", errs.ErrUnsupportedDType)
	}
	shapeValues, err := tensor.Read[int64](shapeTensor)
	if err != nil {
		return err
	}
	dataInputs, err := c.dataInputs(node)
	if err != nil {
		return err
	}
	outName := c.outputNameFor(node.Name)
	if err := c.emitNode(node, "Reshape", dataInputs, nil, outName); err != nil {
		return err
	}
	if inDims, ok := c.shapes[dataInputs[0]]; ok {
		if dims, err := onnxReshapeDims(inDims, shapeValues); err == nil {
			c.shapes[outName] = dims
		}
	}
	c.dtypes[outName] = c.dtypes[dataInputs[0]]
	return nil
}

func (c *tfConverter) convertTranspose(node tfNodeDef) error {
	inputs, err := c.dataInputs(node)
	if err != nil {
		return err
	}
	if len(inputs) != 1 {
		return fmt.Errorf("%w: Transpose membutuhkan satu input", errs.ErrInvalidArgument)
	}
	attrs := map[string]ONNXAttribute{}
	perm, present := attrInt64s(node, "perm")
	if present {
		attrs["perm"] = ONNXAttribute{Name: "perm", Kind: ONNXAttributeInts, Ints: perm}
	}
	outName := c.outputNameFor(node.Name)
	if err := c.emitNode(node, "Transpose", inputs, attrs, outName); err != nil {
		return err
	}
	if inDims, ok := c.shapes[inputs[0]]; ok {
		effective := perm
		if !present {
			// Tanpa perm, TF membalik urutan sumbu — sama seperti ONNX.
			effective = make([]int64, len(inDims))
			for i := range inDims {
				effective[i] = int64(len(inDims) - 1 - i)
			}
		}
		if len(effective) == len(inDims) {
			outDims := make([]int64, len(inDims))
			valid := true
			for pos, ax := range effective {
				idx := ax
				if idx < 0 {
					idx += int64(len(inDims))
				}
				if idx < 0 || idx >= int64(len(inDims)) {
					valid = false
					break
				}
				outDims[pos] = inDims[idx]
			}
			if valid {
				c.shapes[outName] = outDims
			}
		}
	}
	c.dtypes[outName] = c.dtypes[inputs[0]]
	return nil
}

func (c *tfConverter) convertReduce(node tfNodeDef) error {
	inputs, err := c.dataInputs(node)
	if err != nil {
		return err
	}
	if len(inputs) < 1 {
		return fmt.Errorf("%w: operator %q membutuhkan input data", errs.ErrInvalidArgument, node.Op)
	}
	attrs := map[string]ONNXAttribute{}
	if attrBoolVal(node, "keep_dims") {
		attrs["keepdims"] = ONNXAttribute{Name: "keepdims", Kind: ONNXAttributeInt, Int: 1}
	}
	outName := c.outputNameFor(node.Name)
	if err := c.emitNode(node, node.Op, inputs, attrs, outName); err != nil {
		return err
	}
	c.dtypes[outName] = c.dtypes[inputs[0]]
	if inDims, ok := c.shapes[inputs[0]]; ok && len(inputs) >= 2 {
		if axesData, isConst := c.constTensorByONNXName(inputs[1]); isConst {
			axesTensor, err := axesData.materialize()
			if err != nil {
				return err
			}
			if axes, err := tensor.Read[int64](axesTensor); err == nil {
				if normalized, err := normalizeReduceAxes(axes, len(inDims), node.Op); err == nil {
					keep := attrBoolVal(node, "keep_dims")
					axisSet := make(map[int]struct{}, len(normalized))
					for _, ax := range normalized {
						axisSet[ax] = struct{}{}
					}
					var outDims []int64
					for i, d := range inDims {
						if _, reduced := axisSet[i]; reduced {
							if keep {
								outDims = append(outDims, 1)
							}
							continue
						}
						outDims = append(outDims, d)
					}
					c.shapes[outName] = outDims
				}
			}
		}
	}
	return nil
}
