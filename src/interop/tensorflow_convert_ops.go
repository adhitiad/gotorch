package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Translasi operator GraphDef TF -> model ONNX (subset beku T42.2).
// Nilai yang dihasilkan selalu bernama nilai ONNX; alias memetakan nama
// tensor TF ke nama nilai ONNX untuk Identity dan rename signature.

func (c *tfConverter) convertNode(node tfNodeDef) error {
	switch node.Op {
	case "Placeholder":
		return nil
	case "Const":
		return c.convertConst(node)
	case "Identity":
		inputs, err := c.dataInputs(node)
		if err != nil {
			return err
		}
		if len(inputs) != 1 {
			return fmt.Errorf("%w: Identity %q membutuhkan tepat satu input", errs.ErrInvalidArgument, node.Name)
		}
		// Selalu elisi: op Identity ONNX tidak terdaftar di builder
		// GoTorch, dan rename output signature sudah dipropagasi ke
		// node penghasil (computeOutputHints), jadi nilai input sudah
		// bernama nama final yang benar.
		c.alias[node.Name] = inputs[0]
		return nil
	case "NoOp":
		return nil
	case "MatMul":
		return c.convertMatMul(node)
	case "BiasAdd":
		return c.convertBiasAdd(node)
	case "Add", "AddV2", "Sub", "Mul", "Div":
		return c.convertBinary(node)
	case "Neg", "Exp", "Log", "Relu", "Sigmoid", "Tanh":
		return c.convertUnary(node)
	case "Conv2D":
		return c.convertConv(node)
	case "MaxPool":
		return c.convertPool(node, false)
	case "AvgPool":
		return c.convertPool(node, true)
	case "Softmax", "LogSoftmax":
		return c.convertSoftmax(node)
	case "Reshape":
		return c.convertReshape(node)
	case "Transpose":
		return c.convertTranspose(node)
	case "ReduceMean", "ReduceSum":
		return c.convertReduce(node)
	default:
		return fmt.Errorf("%w: TensorFlow operator %q is outside the frozen subset", errs.ErrUnsupportedOperation, node.Op)
	}
}

func (c *tfConverter) convertConst(node tfNodeDef) error {
	value, ok, err := c.constTensor(node.Name)
	if err != nil {
		return err
	}
	if !ok {
		return fmt.Errorf("%w: Const node %q has no tensor value attribute", errs.ErrInvalidSerialization, node.Name)
	}
	metadata, err := value.Metadata()
	if err != nil {
		return err
	}
	if err := c.model.SetInitializer(c.outputNameFor(node.Name), value); err != nil {
		return err
	}
	outName := c.outputNameFor(node.Name)
	c.shapes[outName] = append([]int64(nil), metadata.Shape().Dims()...)
	c.dtypes[outName] = metadata.DType()
	c.alias[node.Name] = outName
	return nil
}

func (c *tfConverter) emitNode(tfNode tfNodeDef, op string, inputs []string, attrs map[string]ONNXAttribute, outputName string) error {
	node := ONNXNode{Name: tfNode.Name, OpType: op, Inputs: inputs, Outputs: []string{outputName}, Attributes: attrs}
	if node.Attributes == nil {
		node.Attributes = map[string]ONNXAttribute{}
	}
	if err := c.model.AddNode(node); err != nil {
		return err
	}
	c.alias[tfNode.Name] = outputName
	return nil
}

func (c *tfConverter) convertBinary(node tfNodeDef) error {
	inputs, err := c.dataInputs(node)
	if err != nil {
		return err
	}
	if len(inputs) != 2 {
		return fmt.Errorf("%w: operator %q membutuhkan dua input", errs.ErrInvalidArgument, node.Op)
	}
	op := node.Op
	if op == "AddV2" {
		op = "Add"
	}
	outName := c.outputNameFor(node.Name)
	if err := c.emitNode(node, op, inputs, nil, outName); err != nil {
		return err
	}
	if a, okA := c.shapes[inputs[0]]; okA {
		if b, okB := c.shapes[inputs[1]]; okB {
			if dims, err := tfBroadcastDims(a, b); err == nil {
				c.shapes[outName] = dims
			}
		}
	}
	c.dtypes[outName] = c.dtypes[inputs[0]]
	return nil
}

func (c *tfConverter) convertUnary(node tfNodeDef) error {
	inputs, err := c.dataInputs(node)
	if err != nil {
		return err
	}
	if len(inputs) != 1 {
		return fmt.Errorf("%w: operator %q membutuhkan satu input", errs.ErrInvalidArgument, node.Op)
	}
	outName := c.outputNameFor(node.Name)
	if err := c.emitNode(node, node.Op, inputs, nil, outName); err != nil {
		return err
	}
	c.shapes[outName] = cloneDims(c.shapes[inputs[0]])
	c.dtypes[outName] = c.dtypes[inputs[0]]
	return nil
}

func (c *tfConverter) transposePermForRank(rank int) ([]int64, error) {
	if rank < 2 {
		return nil, fmt.Errorf("%w: MatMul transpose requires rank>=2 input with known shape", errs.ErrInvalidArgument)
	}
	perm := make([]int64, rank)
	for i := range perm {
		perm[i] = int64(i)
	}
	perm[rank-2], perm[rank-1] = int64(rank-1), int64(rank-2)
	return perm, nil
}

func (c *tfConverter) convertMatMul(node tfNodeDef) error {
	inputs, err := c.dataInputs(node)
	if err != nil {
		return err
	}
	if len(inputs) != 2 {
		return fmt.Errorf("%w: MatMul membutuhkan dua input", errs.ErrInvalidArgument)
	}
	aName, bName := inputs[0], inputs[1]
	if attrBoolVal(node, "transpose_a") {
		perm, err := c.transposePermForRank(len(c.shapes[aName]))
		if err != nil {
			return err
		}
		transposed := aName + "__transposed_a__" + node.Name
		if err := c.model.AddNode(ONNXNode{
			Name: node.Name + "/transpose_a", OpType: "Transpose", Inputs: []string{aName}, Outputs: []string{transposed},
			Attributes: map[string]ONNXAttribute{"perm": {Name: "perm", Kind: ONNXAttributeInts, Ints: perm}},
		}); err != nil {
			return err
		}
		aName = transposed
	}
	if attrBoolVal(node, "transpose_b") {
		perm, err := c.transposePermForRank(len(c.shapes[bName]))
		if err != nil {
			return err
		}
		transposed := bName + "__transposed_b__" + node.Name
		if err := c.model.AddNode(ONNXNode{
			Name: node.Name + "/transpose_b", OpType: "Transpose", Inputs: []string{bName}, Outputs: []string{transposed},
			Attributes: map[string]ONNXAttribute{"perm": {Name: "perm", Kind: ONNXAttributeInts, Ints: perm}},
		}); err != nil {
			return err
		}
		bName = transposed
	}
	outName := c.outputNameFor(node.Name)
	if err := c.emitNode(node, "MatMul", []string{aName, bName}, nil, outName); err != nil {
		return err
	}
	if a, okA := c.shapes[inputs[0]]; okA {
		if b, okB := c.shapes[inputs[1]]; okB {
			// Terapkan transpose_a/b pada bentuk untuk pelacakan.
			ea, eb := cloneDims(a), cloneDims(b)
			if attrBoolVal(node, "transpose_a") && len(ea) >= 2 {
				ea[len(ea)-2], ea[len(ea)-1] = ea[len(ea)-1], ea[len(ea)-2]
			}
			if attrBoolVal(node, "transpose_b") && len(eb) >= 2 {
				eb[len(eb)-2], eb[len(eb)-1] = eb[len(eb)-1], eb[len(eb)-2]
			}
			if dims, err := tfMatMulDims(ea, eb); err == nil {
				c.shapes[outName] = dims
			}
		}
	}
	c.dtypes[outName] = c.dtypes[inputs[0]]
	return nil
}

func (c *tfConverter) convertBiasAdd(node tfNodeDef) error {
	format := attrStringVal(node, "data_format")
	if format == "" {
		format = "NHWC"
	}
	if format != "NHWC" && format != "NCHW" {
		return fmt.Errorf("%w: BiasAdd data_format %q tidak didukung", errs.ErrUnsupportedOperation, format)
	}
	inputs, err := c.dataInputs(node)
	if err != nil {
		return err
	}
	if len(inputs) != 2 {
		return fmt.Errorf("%w: BiasAdd membutuhkan dua input", errs.ErrInvalidArgument)
	}
	dataName, biasName := inputs[0], inputs[1]
	if format == "NCHW" {
		// BiasAdd NCHW menambahkan bias [C] pada sumbu channel; Add ONNX
		// menyelaraskan dari belakang sehingga bias rank-1 harus menjadi
		// [1,C,1,1]. NHWC tidak butuh reshape: [C] selaras dengan sumbu
		// terakhir yang memang channel.
		biasDims := c.shapes[biasName]
		if len(biasDims) != 1 {
			return fmt.Errorf("%w: BiasAdd NCHW membutuhkan bias rank-1 dengan bentuk terlacak, dapat %v", errs.ErrUnsupportedOperation, biasDims)
		}
		reshapedName := biasName + "__bias_nchw__" + node.Name
		if biasData, isConst := c.constTensorByONNXName(biasName); isConst {
			biasTensor, err := biasData.materialize()
			if err != nil {
				return err
			}
			reshaped, err := biasTensor.Reshape(1, biasDims[0], 1, 1)
			if err != nil {
				return err
			}
			if err := c.model.SetInitializer(reshapedName, reshaped); err != nil {
				_ = reshaped.Close()
				return err
			}
			_ = reshaped.Close()
		} else {
			shapeInit, err := tensor.From([]int64{1, biasDims[0], 1, 1}, 4)
			if err != nil {
				return err
			}
			shapeName := reshapedName + "__shape"
			if err := c.model.SetInitializer(shapeName, shapeInit); err != nil {
				_ = shapeInit.Close()
				return err
			}
			_ = shapeInit.Close()
			if err := c.model.AddNode(ONNXNode{
				Name: node.Name + "/bias_reshape", OpType: "Reshape", Inputs: []string{biasName, shapeName}, Outputs: []string{reshapedName},
			}); err != nil {
				return err
			}
		}
		c.shapes[reshapedName] = []int64{1, biasDims[0], 1, 1}
		biasName = reshapedName
	}
	outName := c.outputNameFor(node.Name)
	if err := c.emitNode(node, "Add", []string{dataName, biasName}, nil, outName); err != nil {
		return err
	}
	c.shapes[outName] = cloneDims(c.shapes[dataName])
	c.dtypes[outName] = c.dtypes[dataName]
	return nil
}
