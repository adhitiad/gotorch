package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/errs"
)

func (l *onnxLowerer) lowerReduce(node *ONNXNode) error {
	inputs, err := l.resolveInputs(node)
	if err != nil {
		return err
	}
	if len(inputs) == 0 || inputs[0] == nil {
		return fmt.Errorf("%w: operator %q membutuhkan input data", errs.ErrInvalidArgument, node.OpType)
	}
	data := inputs[0]
	keepDims := attributeInt(node, "keepdims") != 0
	var axes []int64
	if len(node.Inputs) >= 2 && node.Inputs[1] != "" {
		init, present := l.initializer(node.Inputs[1])
		if !present {
			return fmt.Errorf("%w: operator %q axes input %q bukan initializer konstan untuk lowering", errs.ErrUnsupportedOperation, node.OpType, node.Inputs[1])
		}
		meta, err := init.Metadata()
		if err != nil {
			return err
		}
		if meta.DType() != dtype.Int64 {
			return fmt.Errorf("%w: operator %q axes input harus int64", errs.ErrUnsupportedDType, node.OpType)
		}
		axes, err = tensor.Read[int64](init)
		if err != nil {
			return err
		}
	} else if values, present := attributeIntsValue(node, "axes"); present {
		axes = values
	} else if attr, present := node.Attributes["axes"]; present && attr.Kind == ONNXAttributeInt {
		axes = []int64{attr.Int}
	}
	rank := len(data.Shape)
	if len(axes) == 0 {
		axes = allAxes(rank)
	}
	normalized, err := normalizeReduceAxes(axes, rank, node.OpType)
	if err != nil {
		return err
	}
	axisSet := make(map[int]struct{}, len(normalized))
	for _, ax := range normalized {
		axisSet[ax] = struct{}{}
	}
	var outDims []int64
	for i, d := range data.Shape {
		if _, reduced := axisSet[i]; reduced {
			if keepDims {
				outDims = append(outDims, 1)
			}
			continue
		}
		outDims = append(outDims, d)
	}
	op := compiler.OpSumAxes
	if node.OpType == "ReduceMean" {
		op = compiler.OpMeanAxes
	}
	attrs := compiler.NodeAttrs{
		compiler.AttrAxes:     normalized,
		compiler.AttrKeepDims: keepDims,
	}
	_, err = l.newOutput(*node, op, attrs, []*compiler.Value{data}, data.DType, outDims)
	return err
}

func (l *onnxLowerer) lowerTranspose(node *ONNXNode) error {
	inputs, err := l.resolveInputs(node)
	if err != nil {
		return err
	}
	if len(inputs) != 1 || inputs[0] == nil {
		return fmt.Errorf("%w: Transpose membutuhkan satu input", errs.ErrInvalidArgument)
	}
	perm, err := resolveTransposePerm(node, len(inputs[0].Shape))
	if err != nil {
		return err
	}
	outDims := make([]int64, len(inputs[0].Shape))
	for pos, ax := range perm {
		outDims[pos] = inputs[0].Shape[ax]
	}
	attrs := compiler.NodeAttrs{compiler.AttrPerm: perm}
	_, err = l.newOutput(*node, compiler.OpTranspose, attrs, inputs, inputs[0].DType, outDims)
	return err
}

func (l *onnxLowerer) lowerReshape(node *ONNXNode) error {
	if len(node.Inputs) != 2 || node.Inputs[0] == "" || node.Inputs[1] == "" {
		return fmt.Errorf("%w: Reshape membutuhkan input data dan shape", errs.ErrInvalidArgument)
	}
	if attributeInt(node, "allowzero") != 0 {
		return fmt.Errorf("%w: Reshape allowzero=true tidak didukung lowering", errs.ErrUnsupportedOperation)
	}
	init, present := l.initializer(node.Inputs[1])
	if !present {
		return fmt.Errorf("%w: Reshape shape input %q bukan initializer konstan untuk lowering", errs.ErrUnsupportedOperation, node.Inputs[1])
	}
	meta, err := init.Metadata()
	if err != nil {
		return err
	}
	if meta.DType() != dtype.Int64 {
		return fmt.Errorf("%w: Reshape shape input harus int64", errs.ErrUnsupportedDType)
	}
	shapeValues, err := tensor.Read[int64](init)
	if err != nil {
		return err
	}
	data, err := l.resolveInput(node.Inputs[0])
	if err != nil {
		return err
	}
	outDims, err := onnxReshapeDims(data.Shape, shapeValues)
	if err != nil {
		return err
	}
	shapeInts := make([]int, len(outDims))
	for i, d := range outDims {
		shapeInts[i] = int(d)
	}
	attrs := compiler.NodeAttrs{compiler.AttrShape: shapeInts}
	_, err = l.newOutput(*node, compiler.OpReshape, attrs, []*compiler.Value{data}, data.DType, outDims)
	return err
}

func (l *onnxLowerer) lowerSoftmax(node *ONNXNode, log bool) error {
	inputs, err := l.resolveInputs(node)
	if err != nil {
		return err
	}
	if len(inputs) != 1 || inputs[0] == nil {
		return fmt.Errorf("%w: operator %q membutuhkan satu input", errs.ErrInvalidArgument, node.OpType)
	}
	axis, err := normalizeSoftmaxAxisNode(node, len(inputs[0].Shape))
	if err != nil {
		return err
	}
	attrs := compiler.NodeAttrs{compiler.AttrAxis: axis}
	soft, err := l.graph.AddNodeWithAttrs(compiler.OpSoftmax, attrs, inputs[0])
	if err != nil {
		return err
	}
	softOut := soft.Outputs[0]
	softOut.DType = inputs[0].DType
	softOut.Shape = append([]int64(nil), inputs[0].Shape...)
	if !log {
		l.recordOutputs(*node, softOut)
		return nil
	}
	logNode, err := l.graph.AddNode(compiler.OpLog, softOut)
	if err != nil {
		return err
	}
	out := logNode.Outputs[0]
	out.DType = inputs[0].DType
	out.Shape = append([]int64(nil), inputs[0].Shape...)
	l.recordOutputs(*node, out)
	return nil
}

func (l *onnxLowerer) recordOutputs(node ONNXNode, value *compiler.Value) {
	key := node.Name
	if key == "" {
		key = fmt.Sprintf("node-out-%d", value.ID)
	}
	l.report.NodeMapping[key] = fmt.Sprint(int64(value.From.ID))
	for _, name := range node.Outputs {
		l.values[name] = value
		l.report.ValueMapping[name] = int64(value.ID)
	}
}

// lowerGemm menurunkan Gemm sebagai rangkaian Transpose?(B) -> MatMul ->
// Mul(alpha)? -> Add(beta*C)? dengan konstanta skalar yang dibroadcast.
func (l *onnxLowerer) lowerGemm(node *ONNXNode) error {
	if attributeInt(node, "transA") != 0 {
		return fmt.Errorf("%w: Gemm transA=true tidak didukung lowering", errs.ErrUnsupportedOperation)
	}
	transB := attributeInt(node, "transB")
	if transB != 0 && transB != 1 {
		return fmt.Errorf("%w: Gemm transB %d tidak valid", errs.ErrInvalidArgument, transB)
	}
	alpha := attributeFloatValue(node, "alpha", 1)
	beta := attributeFloatValue(node, "beta", 1)
	inputs, err := l.resolveInputs(node)
	if err != nil {
		return err
	}
	if len(inputs) < 2 || inputs[0] == nil || inputs[1] == nil {
		return fmt.Errorf("%w: Gemm membutuhkan input A dan B", errs.ErrInvalidArgument)
	}
	aVal, bVal := inputs[0], inputs[1]
	if aVal.DType != bVal.DType {
		return fmt.Errorf("%w: Gemm input dtypes %s dan %s tidak cocok", errs.ErrUnsupportedDType, aVal.DType, bVal.DType)
	}
	if len(aVal.Shape) != 2 || len(bVal.Shape) != 2 {
		return fmt.Errorf("%w: Gemm hanya mendukung input rank-2, dapat A %v B %v", errs.ErrInvalidArgument, aVal.Shape, bVal.Shape)
	}
	m, kDim := aVal.Shape[0], aVal.Shape[1]
	var n int64
	if transB == 0 {
		if bVal.Shape[0] != kDim {
			return fmt.Errorf("%w: Gemm dimensi dalam tidak cocok: A %v B %v transB=0", errs.ErrInvalidArgument, aVal.Shape, bVal.Shape)
		}
		n = bVal.Shape[1]
	} else {
		if bVal.Shape[1] != kDim {
			return fmt.Errorf("%w: Gemm dimensi dalam tidak cocok: A %v B %v transB=1", errs.ErrInvalidArgument, aVal.Shape, bVal.Shape)
		}
		n = bVal.Shape[0]
	}
	current := aVal
	bEff := bVal
	if transB == 1 {
		transposeAttrs := compiler.NodeAttrs{compiler.AttrPerm: []int{1, 0}}
		bNode, err := l.graph.AddNodeWithAttrs(compiler.OpTranspose, transposeAttrs, bVal)
		if err != nil {
			return err
		}
		bEff = bNode.Outputs[0]
		bEff.DType = bVal.DType
		bEff.Shape = []int64{bVal.Shape[1], bVal.Shape[0]}
	}
	outDims := []int64{m, n}
	matmulNode, err := l.graph.AddNode(compiler.OpMatMul, current, bEff)
	if err != nil {
		return err
	}
	current = matmulNode.Outputs[0]
	current.DType = aVal.DType
	current.Shape = append([]int64(nil), outDims...)
	if alpha != 1 {
		alphaConst, err := l.scalarConstant(aVal.DType, alpha)
		if err != nil {
			return err
		}
		mulNode, err := l.graph.AddNode(compiler.OpMul, current, alphaConst)
		if err != nil {
			return err
		}
		current = mulNode.Outputs[0]
		current.DType = aVal.DType
		current.Shape = append([]int64(nil), outDims...)
	}
	if len(inputs) >= 3 && inputs[2] != nil {
		cVal := inputs[2]
		if cVal.DType != aVal.DType {
			return fmt.Errorf("%w: Gemm C dtype %s tidak cocok dengan A %s", errs.ErrUnsupportedDType, cVal.DType, aVal.DType)
		}
		biasVal := cVal
		if beta != 1 {
			betaConst, err := l.scalarConstant(aVal.DType, beta)
			if err != nil {
				return err
			}
			mulNode, err := l.graph.AddNode(compiler.OpMul, cVal, betaConst)
			if err != nil {
				return err
			}
			biasVal = mulNode.Outputs[0]
			biasVal.DType = cVal.DType
			biasVal.Shape = append([]int64(nil), cVal.Shape...)
		}
		addNode, err := l.graph.AddNode(compiler.OpAdd, current, biasVal)
		if err != nil {
			return err
		}
		current = addNode.Outputs[0]
		current.DType = aVal.DType
		current.Shape = append([]int64(nil), outDims...)
	}
	l.recordOutputs(*node, current)
	return nil
}

func (l *onnxLowerer) lowerConcat(node *ONNXNode) error {
	inputs, err := l.resolveInputs(node)
	if err != nil {
		return err
	}
	var dataInputs []*compiler.Value
	for _, v := range inputs {
		if v == nil {
			return fmt.Errorf("%w: operator %q memiliki input kosong", errs.ErrInvalidArgument, node.OpType)
		}
		dataInputs = append(dataInputs, v)
	}
	if len(dataInputs) == 0 {
		return fmt.Errorf("%w: operator %q tidak memiliki input", errs.ErrInvalidArgument, node.OpType)
	}
	dt := dataInputs[0].DType
	for _, v := range dataInputs[1:] {
		if v.DType != dt {
			return fmt.Errorf("%w: operator %q input dtypes tidak cocok", errs.ErrUnsupportedDType, node.OpType)
		}
	}
	rank := len(dataInputs[0].Shape)
	axis, err := resolveConcatAxis(node, rank)
	if err != nil {
		return err
	}
	outDims := append([]int64(nil), dataInputs[0].Shape...)
	var sum int64
	for _, v := range dataInputs {
		if len(v.Shape) != rank {
			return fmt.Errorf("%w: operator %q input rank %d tidak cocok dengan rank %d", errs.ErrInvalidArgument, node.OpType, len(v.Shape), rank)
		}
		for d := range v.Shape {
			if d != axis && v.Shape[d] != outDims[d] {
				return fmt.Errorf("%w: operator %q dimensi non-axis %v tidak cocok antar input", errs.ErrInvalidArgument, node.OpType, v.Shape)
			}
		}
		sum, err = checkedArtifactAdd(sum, v.Shape[axis])
		if err != nil {
			return err
		}
	}
	outDims[axis] = sum
	attrs := compiler.NodeAttrs{compiler.AttrAxis: axis}
	_, err = l.newOutput(*node, compiler.OpConcat, attrs, dataInputs, dt, outDims)
	return err
}
