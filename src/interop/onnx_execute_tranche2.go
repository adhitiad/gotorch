package interop

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Eksekutor tranche kedua T42.1: Concat dan Conv berjalan melalui kernel
// compute backend (dengan bias Conv ditambahkan executor setelah kernel,
// sesuai kontrak kernel compute yang tidak menyertakan bias), sedangkan
// MaxPool/AveragePool/LayerNorm/Gelu adalah kernel executor Pure Go
// mengikuti pola QOperator.

func (e *ONNXExecutor) executeConcatNode(ctx context.Context, node *ONNXNode, alignedInputs []*tensor.Tensor, entry ONNXExecutableOp) error {
	var inputs []*tensor.Tensor
	for _, t := range alignedInputs {
		if t == nil {
			return fmt.Errorf("%w: operator %q memiliki input kosong", errs.ErrInvalidArgument, node.OpType)
		}
		inputs = append(inputs, t)
	}
	if len(inputs) == 0 {
		return fmt.Errorf("%w: operator %q tidak memiliki input", errs.ErrInvalidArgument, node.OpType)
	}
	outputDType, err := validateComputeInputDTypes(node, inputs, entry)
	if err != nil {
		return err
	}
	firstMeta, err := inputs[0].Metadata()
	if err != nil {
		return err
	}
	rank := len(firstMeta.Shape().Dims())
	axis, err := resolveConcatAxis(node, rank)
	if err != nil {
		return err
	}
	axisSum := int64(0)
	for _, t := range inputs {
		meta, err := t.Metadata()
		if err != nil {
			return err
		}
		dims := meta.Shape().Dims()
		if len(dims) != rank {
			return fmt.Errorf("%w: operator %q input rank %d tidak cocok dengan rank %d", errs.ErrInvalidArgument, node.OpType, len(dims), rank)
		}
		for d := range dims {
			if d != axis && dims[d] != firstMeta.Shape().Dims()[d] {
				return fmt.Errorf("%w: operator %q dimensi non-axis %v tidak cocok antar input", errs.ErrInvalidArgument, node.OpType, dims)
			}
		}
		axisSum, err = checkedArtifactAdd(axisSum, dims[axis])
		if err != nil {
			return err
		}
	}
	outDims := append([]int64(nil), firstMeta.Shape().Dims()...)
	outDims[axis] = axisSum
	if err := e.checkOutputElements(outDims); err != nil {
		return err
	}
	out, err := tensor.NewTensor(outputDType, outDims...)
	if err != nil {
		return err
	}
	invocation, cleanup, err := buildComputeInvocation(inputs, []*tensor.Tensor{out})
	if err != nil {
		_ = out.Close()
		return err
	}
	defer cleanup()
	spec := compute.KernelSpec{Operation: entry.ComputeOp, DType: outputDType, Layout: tensor.LayoutContiguous, Axes: []int{axis}}
	if err := e.runCompute(ctx, spec, invocation); err != nil {
		_ = out.Close()
		return fmt.Errorf("eksekusi compute %s: %w", entry.ComputeOp, err)
	}
	e.values[node.Outputs[0]] = out
	return nil
}

func (e *ONNXExecutor) executeConvNode(ctx context.Context, node *ONNXNode, alignedInputs []*tensor.Tensor, entry ONNXExecutableOp) error {
	if len(alignedInputs) < 2 || alignedInputs[0] == nil || alignedInputs[1] == nil {
		return fmt.Errorf("%w: operator %q membutuhkan input X dan W", errs.ErrInvalidArgument, node.OpType)
	}
	params, err := resolveONNXConvParams(node)
	if err != nil {
		return err
	}
	xTensor, wTensor := alignedInputs[0], alignedInputs[1]
	outputDType, err := validateComputeInputDTypes(node, []*tensor.Tensor{xTensor, wTensor}, entry)
	if err != nil {
		return err
	}
	xMeta, err := xTensor.Metadata()
	if err != nil {
		return err
	}
	wMeta, err := wTensor.Metadata()
	if err != nil {
		return err
	}
	xDims, wDims := xMeta.Shape().Dims(), wMeta.Shape().Dims()
	if kernelShape, present := attributeIntsValue(node, "kernel_shape"); present {
		if len(wDims) == 4 && (kernelShape[0] != wDims[2] || kernelShape[1] != wDims[3]) {
			return fmt.Errorf("%w: operator %q kernel_shape %v tidak cocok dengan bobot %v", errs.ErrInvalidArgument, node.OpType, kernelShape, wDims)
		}
	}
	outDims, err := onnxConvOutputDims(xDims, wDims, params)
	if err != nil {
		return err
	}
	if err := e.checkOutputElements(outDims); err != nil {
		return err
	}
	out, err := tensor.NewTensor(outputDType, outDims...)
	if err != nil {
		return err
	}
	invocation, cleanup, err := buildComputeInvocation([]*tensor.Tensor{xTensor, wTensor}, []*tensor.Tensor{out})
	if err != nil {
		_ = out.Close()
		return err
	}
	defer cleanup()
	spec := compute.KernelSpec{
		Operation: entry.ComputeOp, DType: outputDType, Layout: tensor.LayoutContiguous,
		Stride:   []int{int(params.stride[0]), int(params.stride[1])},
		Padding:  []int{int(params.padding[0]), int(params.padding[1])},
		Dilation: []int{int(params.dilation[0]), int(params.dilation[1])},
		Groups:   int(params.group),
	}
	if err := e.runCompute(ctx, spec, invocation); err != nil {
		_ = out.Close()
		return fmt.Errorf("eksekusi compute %s: %w", entry.ComputeOp, err)
	}
	// Bias opsional ditambahkan executor (kernel compute tidak menyertakannya).
	if len(alignedInputs) >= 3 && alignedInputs[2] != nil {
		if err := addConvBias(out, alignedInputs[2], outDims); err != nil {
			_ = out.Close()
			return err
		}
	}
	e.values[node.Outputs[0]] = out
	return nil
}

func addConvBias(out *tensor.Tensor, bias *tensor.Tensor, outDims []int64) error {
	biasMeta, err := bias.Metadata()
	if err != nil {
		return err
	}
	biasDims := biasMeta.Shape().Dims()
	if len(biasDims) != 1 || biasDims[0] != outDims[1] {
		return fmt.Errorf("%w: Conv bias shape %v tidak cocok dengan channel output %d", errs.ErrInvalidArgument, biasDims, outDims[1])
	}
	values, _, err := readFloat64Values(out, "Conv output")
	if err != nil {
		return err
	}
	biasValues, biasDType, err := readFloat64Values(bias, "Conv bias")
	if err != nil {
		return err
	}
	outMeta, err := out.Metadata()
	if err != nil {
		return err
	}
	if biasDType != outMeta.DType() {
		return fmt.Errorf("%w: Conv bias dtype %s tidak cocok dengan output %s", errs.ErrUnsupportedDType, biasDType, outMeta.DType())
	}
	plane := outDims[2] * outDims[3]
	for i := range values {
		channel := (i / int(plane)) % int(outDims[1])
		values[i] += biasValues[channel]
	}
	return writeFloat64Values(out, values)
}

// executePoolNode mengeksekusi MaxPool/AveragePool 2D. average=false adalah
// MaxPool, true adalah AveragePool dengan count_include_pad=0 (divisor
// hanya elemen jendela di dalam input).
func (e *ONNXExecutor) executePoolNode(ctx context.Context, node *ONNXNode, inputs []*tensor.Tensor, average bool) error {
	if len(inputs) == 0 || inputs[0] == nil {
		return fmt.Errorf("%w: operator %q membutuhkan input data", errs.ErrInvalidArgument, node.OpType)
	}
	if !average && attributeInt(node, "storage_order") != 0 {
		return fmt.Errorf("%w: operator %q storage_order != 0 tidak didukung", errs.ErrUnsupportedOperation, node.OpType)
	}
	if average && attributeInt(node, "count_include_pad") != 0 {
		return fmt.Errorf("%w: operator %q count_include_pad=true tidak didukung", errs.ErrUnsupportedOperation, node.OpType)
	}
	params, err := resolveONNXPoolParams(node)
	if err != nil {
		return err
	}
	dataTensor := inputs[0]
	values, dt, err := readFloat64Values(dataTensor, node.OpType+" input")
	if err != nil {
		return err
	}
	meta, err := dataTensor.Metadata()
	if err != nil {
		return err
	}
	dims := meta.Shape().Dims()
	if len(dims) != 4 {
		return fmt.Errorf("%w: operator %q hanya mendukung input rank-4 NCHW, dapat %v", errs.ErrInvalidArgument, node.OpType, dims)
	}
	outH := onnxPoolOutputDim(dims[2], params.kernel[0], params.stride[0], params.pads[0], params.pads[2], params.dilation[0], params.ceilMode)
	outW := onnxPoolOutputDim(dims[3], params.kernel[1], params.stride[1], params.pads[1], params.pads[3], params.dilation[1], params.ceilMode)
	if outH < 1 || outW < 1 {
		return fmt.Errorf("%w: operator %q ukuran output pooling tidak valid untuk input %v", errs.ErrInvalidArgument, node.OpType, dims)
	}
	outDims := []int64{dims[0], dims[1], outH, outW}
	if err := e.checkOutputElements(outDims); err != nil {
		return err
	}
	outValues := make([]float64, dims[0]*dims[1]*outH*outW)
	for n := int64(0); n < dims[0]; n++ {
		for c := int64(0); c < dims[1]; c++ {
			base := (n*dims[1] + c) * dims[2] * dims[3]
			for oy := int64(0); oy < outH; oy++ {
				for ox := int64(0); ox < outW; ox++ {
					if err := ctx.Err(); err != nil {
						return err
					}
					var acc float64
					var count int64
					best := math.Inf(-1)
					for ky := int64(0); ky < params.kernel[0]; ky++ {
						iy := oy*params.stride[0] - params.pads[0] + ky*params.dilation[0]
						if iy < 0 || iy >= dims[2] {
							continue
						}
						for kx := int64(0); kx < params.kernel[1]; kx++ {
							ix := ox*params.stride[1] - params.pads[1] + kx*params.dilation[1]
							if ix < 0 || ix >= dims[3] {
								continue
							}
							v := values[base+iy*dims[3]+ix]
							if average {
								acc += v
								count++
							} else if v > best {
								best = v
							}
						}
					}
					outIndex := ((n*dims[1]+c)*outH+oy)*outW + ox
					if average {
						if count == 0 {
							return fmt.Errorf("%w: operator %q jendela pooling kosong pada output [%d %d]", errs.ErrInvalidArgument, node.OpType, oy, ox)
						}
						outValues[outIndex] = acc / float64(count)
					} else {
						outValues[outIndex] = best
					}
				}
			}
		}
	}
	out, err := e.allocateNamedOutput(node.Outputs[0], dt, outDims)
	if err != nil {
		return err
	}
	if err := writeFloat64Values(out, outValues); err != nil {
		return err
	}
	e.values[node.Outputs[0]] = out
	return nil
}

// executeLayerNormNode mengeksekusi LayerNorm: normalisasi atas dimensi
// axis..akhir per irisan dengan scale/beta broadcast dari bentuk itu.
func (e *ONNXExecutor) executeLayerNormNode(ctx context.Context, node *ONNXNode, inputs []*tensor.Tensor) error {
	if len(inputs) < 2 || inputs[0] == nil || inputs[1] == nil {
		return fmt.Errorf("%w: LayerNorm membutuhkan input X dan scale", errs.ErrInvalidArgument)
	}
	if attr, present := node.Attributes["stash_type"]; present && attr.Kind == ONNXAttributeInt && attr.Int != 1 {
		return fmt.Errorf("%w: LayerNorm stash_type %d tidak didukung", errs.ErrUnsupportedOperation, attr.Int)
	}
	epsilon := attributeFloatValue(node, "epsilon", 1e-5)
	dataTensor := inputs[0]
	values, dt, err := readFloat64Values(dataTensor, "LayerNorm input")
	if err != nil {
		return err
	}
	scaleValues, scaleDType, err := readFloat64Values(inputs[1], "LayerNorm scale")
	if err != nil {
		return err
	}
	if scaleDType != dt {
		return fmt.Errorf("%w: LayerNorm scale dtype %s tidak cocok dengan input %s", errs.ErrUnsupportedDType, scaleDType, dt)
	}
	var biasValues []float64
	if len(inputs) >= 3 && inputs[2] != nil {
		var biasDType dtype.DType
		biasValues, biasDType, err = readFloat64Values(inputs[2], "LayerNorm B")
		if err != nil {
			return err
		}
		if biasDType != dt {
			return fmt.Errorf("%w: LayerNorm B dtype %s tidak cocok dengan input %s", errs.ErrUnsupportedDType, biasDType, dt)
		}
	}
	meta, err := dataTensor.Metadata()
	if err != nil {
		return err
	}
	dims := meta.Shape().Dims()
	axis, err := normalizeSoftmaxAxisNode(node, len(dims))
	if err != nil {
		return err
	}
	normSize := int64(1)
	for _, d := range dims[axis:] {
		normSize *= d
	}
	if int64(len(scaleValues)) != normSize {
		return fmt.Errorf("%w: LayerNorm scale shape tidak cocok dengan dimensi ternormalisasi %d", errs.ErrInvalidArgument, normSize)
	}
	if biasValues != nil && int64(len(biasValues)) != normSize {
		return fmt.Errorf("%w: LayerNorm B shape tidak cocok dengan dimensi ternormalisasi %d", errs.ErrInvalidArgument, normSize)
	}
	outValues := make([]float64, len(values))
	slices := int64(len(values)) / normSize
	for s := int64(0); s < slices; s++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		base := s * normSize
		var mean float64
		for j := int64(0); j < normSize; j++ {
			mean += values[base+j]
		}
		mean /= float64(normSize)
		var variance float64
		for j := int64(0); j < normSize; j++ {
			diff := values[base+j] - mean
			variance += diff * diff
		}
		variance /= float64(normSize)
		invStd := 1 / math.Sqrt(variance+epsilon)
		for j := int64(0); j < normSize; j++ {
			v := (values[base+j] - mean) * invStd * scaleValues[j]
			if biasValues != nil {
				v += biasValues[j]
			}
			outValues[base+j] = v
		}
	}
	out, err := e.allocateNamedOutput(node.Outputs[0], dt, dims)
	if err != nil {
		return err
	}
	if err := writeFloat64Values(out, outValues); err != nil {
		return err
	}
	e.values[node.Outputs[0]] = out
	return nil
}

// executeGeluNode mengeksekusi Gelu eksak (approximate=none):
// 0.5*x*(1+erf(x/sqrt(2))).
func (e *ONNXExecutor) executeGeluNode(ctx context.Context, node *ONNXNode, inputs []*tensor.Tensor) error {
	if len(inputs) == 0 || inputs[0] == nil {
		return fmt.Errorf("%w: Gelu membutuhkan input data", errs.ErrInvalidArgument)
	}
	if text := attributeText(node, "approximate"); text != "" && text != "none" {
		return fmt.Errorf("%w: Gelu approximate=%q tidak didukung (hanya none)", errs.ErrUnsupportedOperation, text)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	values, dt, err := readFloat64Values(inputs[0], "Gelu input")
	if err != nil {
		return err
	}
	meta, err := inputs[0].Metadata()
	if err != nil {
		return err
	}
	outValues := make([]float64, len(values))
	sqrt2 := math.Sqrt2
	for i, v := range values {
		outValues[i] = 0.5 * v * (1 + math.Erf(v/sqrt2))
	}
	out, err := e.allocateNamedOutput(node.Outputs[0], dt, meta.Shape().Dims())
	if err != nil {
		return err
	}
	if err := writeFloat64Values(out, outValues); err != nil {
		return err
	}
	e.values[node.Outputs[0]] = out
	return nil
}
