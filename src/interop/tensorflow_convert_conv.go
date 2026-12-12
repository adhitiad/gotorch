package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// tfSpatialPads menghitung pads eksplisit [beginH,beginW,endH,endW] dari
// padding TF VALID/SAME untuk satu dimensi spasial.
func tfSpatialPads(inSize, kernelSize, stride, dilation int64, padding string) (begin, end int64, err error) {
	switch padding {
	case "VALID", "":
		return 0, 0, nil
	case "SAME":
		out := (inSize + stride - 1) / stride
		total := (out-1)*stride + dilation*(kernelSize-1) + 1 - inSize
		if total < 0 {
			total = 0
		}
		return total / 2, total - total/2, nil
	default:
		return 0, 0, fmt.Errorf("%w: TensorFlow padding %q tidak didukung", errs.ErrUnsupportedOperation, padding)
	}
}

func (c *tfConverter) convertConv(node tfNodeDef) error {
	format := attrStringVal(node, "data_format")
	if format == "" {
		format = "NHWC"
	}
	if format != "NHWC" && format != "NCHW" {
		return fmt.Errorf("%w: Conv2D data_format %q tidak didukung", errs.ErrUnsupportedOperation, format)
	}
	inputs, err := c.dataInputs(node)
	if err != nil {
		return err
	}
	if len(inputs) != 2 {
		return fmt.Errorf("%w: Conv2D membutuhkan tepat dua input (value, filter); bias lewat BiasAdd terpisah", errs.ErrInvalidArgument)
	}
	xName, wName := inputs[0], inputs[1]
	filterData, isConst := c.constTensorByONNXName(wName)
	if !isConst {
		return fmt.Errorf("%w: Conv2D filter %q harus konstanta initializer dalam subset beku", errs.ErrInvalidArgument, node.Inputs[1])
	}
	stridesRaw, _ := attrInt64s(node, "strides")
	strides, err := tfSpatialPair(stridesRaw, []int64{1, 1}, "strides")
	if err != nil {
		return err
	}
	dilationsRaw, _ := attrInt64s(node, "dilations")
	dilations, err := tfSpatialPair(dilationsRaw, []int64{1, 1}, "dilations")
	if err != nil {
		return err
	}
	padding := attrStringVal(node, "padding")
	if padding == "" {
		padding = "VALID"
	}
	filterTensor, err := filterData.materialize()
	if err != nil {
		return err
	}
	xDims := c.shapes[xName]
	wMeta, err := filterTensor.Metadata()
	if err != nil {
		return err
	}
	wDims := wMeta.Shape().Dims()
	if len(wDims) != 4 {
		return fmt.Errorf("%w: Conv2D filter rank %d, ingin 4", errs.ErrInvalidArgument, len(wDims))
	}
	// Bentuk spasial TF: NHWC x=[N,H,W,C], W=[kh,kw,inC,outC];
	// NCHW x=[N,C,H,W], W=[outC,inC,kh,kw].
	var inH, inW, kh, kw int64
	if format == "NHWC" {
		if len(xDims) == 4 {
			inH, inW = xDims[1], xDims[2]
		}
		kh, kw = wDims[0], wDims[1]
	} else {
		if len(xDims) == 4 {
			inH, inW = xDims[2], xDims[3]
		}
		kh, kw = wDims[2], wDims[3]
	}
	if inH <= 0 || inW <= 0 {
		return fmt.Errorf("%w: Conv2D membutuhkan dimensi spasial input terdeklarasi untuk konversi padding %q", errs.ErrUnsupportedOperation, padding)
	}
	beginH, endH, err := tfSpatialPads(inH, kh, strides[0], dilations[0], padding)
	if err != nil {
		return err
	}
	beginW, endW, err := tfSpatialPads(inW, kw, strides[1], dilations[1], padding)
	if err != nil {
		return err
	}
	if beginH != endH || beginW != endW {
		return fmt.Errorf("%w: Conv2D SAME padding asimetris [%d %d %d %d] tidak didukung kernel conv executor (pads harus simetris)", errs.ErrUnsupportedOperation, beginH, beginW, endH, endW)
	}

	convInput := xName
	convWeight := wName
	if format == "NHWC" {
		transposed := xName + "__to_nchw__" + node.Name
		if err := c.model.AddNode(ONNXNode{
			Name: node.Name + "/to_nchw", OpType: "Transpose", Inputs: []string{xName}, Outputs: []string{transposed},
			Attributes: map[string]ONNXAttribute{"perm": {Name: "perm", Kind: ONNXAttributeInts, Ints: []int64{0, 3, 1, 2}}},
		}); err != nil {
			return err
		}
		convInput = transposed
		permuted, err := permuteFloatTensor(filterTensor, []int{3, 2, 0, 1})
		if err != nil {
			return err
		}
		permName := wName + "__nchw__" + node.Name
		if err := c.model.SetInitializer(permName, permuted); err != nil {
			_ = permuted.Close()
			return err
		}
		_ = permuted.Close()
		convWeight = permName
	}
	attrs := map[string]ONNXAttribute{
		"pads":      {Name: "pads", Kind: ONNXAttributeInts, Ints: []int64{beginH, beginW, endH, endW}},
		"strides":   {Name: "strides", Kind: ONNXAttributeInts, Ints: strides},
		"dilations": {Name: "dilations", Kind: ONNXAttributeInts, Ints: dilations},
	}
	convOutName := c.outputNameFor(node.Name)
	convTarget := convOutName
	if format == "NHWC" {
		convTarget = convOutName + "__nchw_out"
	}
	if err := c.emitNode(node, "Conv", []string{convInput, convWeight}, attrs, convTarget); err != nil {
		return err
	}
	finalName := convOutName
	if format == "NHWC" {
		back := convOutName
		if err := c.model.AddNode(ONNXNode{
			Name: node.Name + "/to_nhwc", OpType: "Transpose", Inputs: []string{convTarget}, Outputs: []string{back},
			Attributes: map[string]ONNXAttribute{"perm": {Name: "perm", Kind: ONNXAttributeInts, Ints: []int64{0, 2, 3, 1}}},
		}); err != nil {
			return err
		}
		finalName = back
		c.alias[node.Name] = back
	}
	// Pelacakan bentuk ruang TF: output NHWC [N,Hout,Wout,C] / NCHW [N,C,Hout,Wout].
	if len(xDims) == 4 {
		outH := onnxPoolOutputDim(inH, kh, strides[0], beginH, endH, dilations[0], false)
		outW := onnxPoolOutputDim(inW, kw, strides[1], beginW, endW, dilations[1], false)
		if format == "NHWC" {
			c.shapes[finalName] = []int64{xDims[0], outH, outW, wDims[3]}
		} else {
			c.shapes[finalName] = []int64{xDims[0], wDims[0], outH, outW}
		}
	}
	c.dtypes[finalName] = c.dtypes[xName]
	return nil
}

func (c *tfConverter) convertPool(node tfNodeDef, average bool) error {
	format := attrStringVal(node, "data_format")
	if format == "" {
		format = "NHWC"
	}
	if format != "NHWC" && format != "NCHW" {
		return fmt.Errorf("%w: %s data_format %q tidak didukung", errs.ErrUnsupportedOperation, node.Op, format)
	}
	if average && attrBoolVal(node, "count_include_pad") {
		return fmt.Errorf("%w: AvgPool count_include_pad=true tidak didukung konversi", errs.ErrUnsupportedOperation)
	}
	ksizeRaw, hasKsize := attrInt64s(node, "ksize")
	if !hasKsize {
		return fmt.Errorf("%w: %s membutuhkan atribut ksize", errs.ErrInvalidArgument, node.Op)
	}
	ksize, err := tfSpatialPair(ksizeRaw, nil, "ksize")
	if err != nil {
		return err
	}
	stridesRaw, _ := attrInt64s(node, "strides")
	strides, err := tfSpatialPair(stridesRaw, []int64{1, 1}, "strides")
	if err != nil {
		return err
	}
	dilationsRaw, _ := attrInt64s(node, "dilations")
	dilations, err := tfSpatialPair(dilationsRaw, []int64{1, 1}, "dilations")
	if err != nil {
		return err
	}
	padding := attrStringVal(node, "padding")
	if padding == "" {
		padding = "VALID"
	}
	inputs, err := c.dataInputs(node)
	if err != nil {
		return err
	}
	if len(inputs) != 1 {
		return fmt.Errorf("%w: %s membutuhkan satu input", errs.ErrInvalidArgument, node.Op)
	}
	xName := inputs[0]
	xDims := c.shapes[xName]
	var inH, inW int64
	if format == "NHWC" {
		if len(xDims) == 4 {
			inH, inW = xDims[1], xDims[2]
		}
	} else if len(xDims) == 4 {
		inH, inW = xDims[2], xDims[3]
	}
	if inH <= 0 || inW <= 0 {
		return fmt.Errorf("%w: %s membutuhkan dimensi spasial input terdeklarasi untuk konversi padding %q", errs.ErrUnsupportedOperation, node.Op, padding)
	}
	beginH, endH, err := tfSpatialPads(inH, ksize[0], strides[0], dilations[0], padding)
	if err != nil {
		return err
	}
	beginW, endW, err := tfSpatialPads(inW, ksize[1], strides[1], dilations[1], padding)
	if err != nil {
		return err
	}
	poolInput := xName
	if format == "NHWC" {
		transposed := xName + "__to_nchw__" + node.Name
		if err := c.model.AddNode(ONNXNode{
			Name: node.Name + "/to_nchw", OpType: "Transpose", Inputs: []string{xName}, Outputs: []string{transposed},
			Attributes: map[string]ONNXAttribute{"perm": {Name: "perm", Kind: ONNXAttributeInts, Ints: []int64{0, 3, 1, 2}}},
		}); err != nil {
			return err
		}
		poolInput = transposed
	}
	onxOp := "MaxPool"
	if average {
		onxOp = "AveragePool"
	}
	attrs := map[string]ONNXAttribute{
		"kernel_shape": {Name: "kernel_shape", Kind: ONNXAttributeInts, Ints: ksize},
		"strides":      {Name: "strides", Kind: ONNXAttributeInts, Ints: strides},
		"dilations":    {Name: "dilations", Kind: ONNXAttributeInts, Ints: dilations},
		"pads":         {Name: "pads", Kind: ONNXAttributeInts, Ints: []int64{beginH, beginW, endH, endW}},
	}
	outName := c.outputNameFor(node.Name)
	poolTarget := outName
	if format == "NHWC" {
		poolTarget = outName + "__nchw_out"
	}
	if err := c.emitNode(node, onxOp, []string{poolInput}, attrs, poolTarget); err != nil {
		return err
	}
	finalName := poolTarget
	if format == "NHWC" {
		back := outName
		if err := c.model.AddNode(ONNXNode{
			Name: node.Name + "/to_nhwc", OpType: "Transpose", Inputs: []string{poolTarget}, Outputs: []string{back},
			Attributes: map[string]ONNXAttribute{"perm": {Name: "perm", Kind: ONNXAttributeInts, Ints: []int64{0, 2, 3, 1}}},
		}); err != nil {
			return err
		}
		finalName = back
		c.alias[node.Name] = back
	}
	outH := onnxPoolOutputDim(inH, ksize[0], strides[0], beginH, endH, dilations[0], false)
	outW := onnxPoolOutputDim(inW, ksize[1], strides[1], beginW, endW, dilations[1], false)
	if format == "NHWC" {
		if len(xDims) == 4 {
			c.shapes[finalName] = []int64{xDims[0], outH, outW, xDims[3]}
		}
	} else if len(xDims) == 4 {
		c.shapes[finalName] = []int64{xDims[0], xDims[1], outH, outW}
	}
	c.dtypes[finalName] = c.dtypes[xName]
	return nil
}

// permuteFloatTensor memepermutasi sumbu tensor float (F32/F64 saja pada
// subset ini) dan mengembalikan tensor owned baru.
func permuteFloatTensor(t *tensor.Tensor, perm []int) (*tensor.Tensor, error) {
	metadata, err := t.Metadata()
	if err != nil {
		return nil, err
	}
	dt := metadata.DType()
	if dt != dtype.Float32 && dt != dtype.Float64 {
		return nil, fmt.Errorf("%w: permute tensor dtype %s tidak didukung (float32/float64 only)", errs.ErrUnsupportedDType, dt)
	}
	values, _, err := readFloat64Values(t, "permute tensor")
	if err != nil {
		return nil, err
	}
	inDims := metadata.Shape().Dims()
	if len(perm) != len(inDims) {
		return nil, fmt.Errorf("%w: permutasi %v tidak cocok dengan rank %d", errs.ErrInvalidArgument, perm, len(inDims))
	}
	outDims := make([]int64, len(inDims))
	for pos, ax := range perm {
		outDims[pos] = inDims[ax]
	}
	inStrides := make([]int64, len(inDims))
	stride := int64(1)
	for i := len(inDims) - 1; i >= 0; i-- {
		inStrides[i] = stride
		stride *= inDims[i]
	}
	outValues := make([]float64, len(values))
	outNumel := int64(1)
	for _, d := range outDims {
		outNumel *= d
	}
	for flat := int64(0); flat < outNumel; flat++ {
		rem := flat
		coords := make([]int64, len(outDims))
		for i := len(outDims) - 1; i >= 0; i-- {
			coords[i] = rem % outDims[i]
			rem /= outDims[i]
		}
		srcFlat := int64(0)
		for pos, ax := range perm {
			srcFlat += coords[pos] * inStrides[ax]
		}
		outValues[flat] = values[srcFlat]
	}
	out, err := tensor.NewTensor(dt, outDims...)
	if err != nil {
		return nil, err
	}
	if err := writeFloat64Values(out, outValues); err != nil {
		_ = out.Close()
		return nil, err
	}
	return out, nil
}
