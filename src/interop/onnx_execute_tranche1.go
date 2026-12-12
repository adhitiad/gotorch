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

// Eksekutor tranche T42.1: Transpose/Reshape/Softmax berjalan melalui
// kernel compute backend (jalur khusus di executeComputeNode), sedangkan
// Gemm dan LogSoftmax adalah kernel executor yang diimplementasikan
// langsung di berkas ini mengikuti pola QOperator (onnx_qop.go).

// readFloat64Values membaca tensor float32/float64 sebagai []float64.
func readFloat64Values(t *tensor.Tensor, label string) ([]float64, dtype.DType, error) {
	metadata, err := t.Metadata()
	if err != nil {
		return nil, dtype.Invalid, err
	}
	switch metadata.DType() {
	case dtype.Float32:
		raw, err := tensor.Read[float32](t)
		if err != nil {
			return nil, dtype.Invalid, err
		}
		values := make([]float64, len(raw))
		for i, v := range raw {
			values[i] = float64(v)
		}
		return values, dtype.Float32, nil
	case dtype.Float64:
		values, err := tensor.Read[float64](t)
		if err != nil {
			return nil, dtype.Invalid, err
		}
		return values, dtype.Float64, nil
	default:
		return nil, dtype.Invalid, fmt.Errorf("%w: %s dtype %s harus float32 atau float64", errs.ErrUnsupportedDType, label, metadata.DType())
	}
}

// writeFloat64Values menulis []float64 ke tensor sesuai dtype targetnya.
func writeFloat64Values(t *tensor.Tensor, values []float64) error {
	metadata, err := t.Metadata()
	if err != nil {
		return err
	}
	switch metadata.DType() {
	case dtype.Float32:
		out := make([]float32, len(values))
		for i, v := range values {
			out[i] = float32(v)
		}
		return tensor.Write(t, out)
	case dtype.Float64:
		return tensor.Write(t, values)
	default:
		return fmt.Errorf("%w: dtype %s harus float32 atau float64", errs.ErrUnsupportedDType, metadata.DType())
	}
}

func (e *ONNXExecutor) executeTransposeNode(ctx context.Context, node *ONNXNode, alignedInputs []*tensor.Tensor, entry ONNXExecutableOp) error {
	if len(alignedInputs) == 0 || alignedInputs[0] == nil {
		return fmt.Errorf("%w: operator %q membutuhkan input data", errs.ErrInvalidArgument, node.OpType)
	}
	dataTensor := alignedInputs[0]
	outputDType, err := validateComputeInputDTypes(node, []*tensor.Tensor{dataTensor}, entry)
	if err != nil {
		return err
	}
	meta, err := dataTensor.Metadata()
	if err != nil {
		return err
	}
	inDims := meta.Shape().Dims()
	perm, err := resolveTransposePerm(node, len(inDims))
	if err != nil {
		return err
	}
	outDims := make([]int64, len(inDims))
	for pos, ax := range perm {
		outDims[pos] = inDims[ax]
	}
	if err := e.checkOutputElements(outDims); err != nil {
		return err
	}
	out, err := tensor.NewTensor(outputDType, outDims...)
	if err != nil {
		return err
	}
	invocation, cleanup, err := buildComputeInvocation([]*tensor.Tensor{dataTensor}, []*tensor.Tensor{out})
	if err != nil {
		_ = out.Close()
		return err
	}
	defer cleanup()
	spec := compute.KernelSpec{Operation: entry.ComputeOp, DType: outputDType, Layout: tensor.LayoutContiguous, Axes: perm}
	if err := e.runCompute(ctx, spec, invocation); err != nil {
		_ = out.Close()
		return fmt.Errorf("eksekusi compute %s: %w", entry.ComputeOp, err)
	}
	e.values[node.Outputs[0]] = out
	return nil
}

func (e *ONNXExecutor) executeReshapeNode(ctx context.Context, node *ONNXNode, alignedInputs []*tensor.Tensor, entry ONNXExecutableOp) error {
	if len(alignedInputs) < 2 || alignedInputs[0] == nil || alignedInputs[1] == nil {
		return fmt.Errorf("%w: operator %q membutuhkan input data dan shape int64", errs.ErrInvalidArgument, node.OpType)
	}
	if attributeInt(node, "allowzero") != 0 {
		return fmt.Errorf("%w: operator %q allowzero=true tidak didukung solver ini", errs.ErrUnsupportedOperation, node.OpType)
	}
	dataTensor := alignedInputs[0]
	shapeMeta, err := alignedInputs[1].Metadata()
	if err != nil {
		return err
	}
	if shapeMeta.DType() != dtype.Int64 {
		return fmt.Errorf("%w: operator %q input shape harus int64, dapat %s", errs.ErrUnsupportedDType, node.OpType, shapeMeta.DType())
	}
	shapeValues, err := tensor.Read[int64](alignedInputs[1])
	if err != nil {
		return err
	}
	outputDType, err := validateComputeInputDTypes(node, []*tensor.Tensor{dataTensor}, entry)
	if err != nil {
		return err
	}
	meta, err := dataTensor.Metadata()
	if err != nil {
		return err
	}
	outDims, err := onnxReshapeDims(meta.Shape().Dims(), shapeValues)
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
	invocation, cleanup, err := buildComputeInvocation([]*tensor.Tensor{dataTensor}, []*tensor.Tensor{out})
	if err != nil {
		_ = out.Close()
		return err
	}
	defer cleanup()
	spec := compute.KernelSpec{Operation: entry.ComputeOp, DType: outputDType, Layout: tensor.LayoutContiguous}
	if err := e.runCompute(ctx, spec, invocation); err != nil {
		_ = out.Close()
		return fmt.Errorf("eksekusi compute %s: %w", entry.ComputeOp, err)
	}
	e.values[node.Outputs[0]] = out
	return nil
}

func (e *ONNXExecutor) executeSoftmaxNode(ctx context.Context, node *ONNXNode, alignedInputs []*tensor.Tensor, entry ONNXExecutableOp) error {
	if len(alignedInputs) == 0 || alignedInputs[0] == nil {
		return fmt.Errorf("%w: operator %q membutuhkan input data", errs.ErrInvalidArgument, node.OpType)
	}
	dataTensor := alignedInputs[0]
	outputDType, err := validateComputeInputDTypes(node, []*tensor.Tensor{dataTensor}, entry)
	if err != nil {
		return err
	}
	meta, err := dataTensor.Metadata()
	if err != nil {
		return err
	}
	axis, err := normalizeSoftmaxAxisNode(node, len(meta.Shape().Dims()))
	if err != nil {
		return err
	}
	outDims := meta.Shape().Dims()
	out, err := tensor.NewTensor(outputDType, outDims...)
	if err != nil {
		return err
	}
	invocation, cleanup, err := buildComputeInvocation([]*tensor.Tensor{dataTensor}, []*tensor.Tensor{out})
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

// executeGemmNode mengeksekusi Gemm rank-2 (opset 11+):
// Y = alpha * A*B + beta*C dengan transA wajib 0, transB 0/1, dan C
// broadcast ke [M,N] mengikuti aturan broadcast ONNX untuk bias.
// Akumulasi dalam float64; output mengikuti dtype input.
func (e *ONNXExecutor) executeGemmNode(ctx context.Context, node *ONNXNode, inputs []*tensor.Tensor) error {
	if len(inputs) < 2 || inputs[0] == nil || inputs[1] == nil {
		return fmt.Errorf("%w: Gemm membutuhkan input A dan B", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if attributeInt(node, "transA") != 0 {
		return fmt.Errorf("%w: Gemm transA=true tidak didukung", errs.ErrUnsupportedOperation)
	}
	transB := attributeInt(node, "transB")
	if transB != 0 && transB != 1 {
		return fmt.Errorf("%w: Gemm transB %d tidak valid", errs.ErrInvalidArgument, transB)
	}
	alpha := attributeFloatValue(node, "alpha", 1)
	beta := attributeFloatValue(node, "beta", 1)

	aValues, aDType, err := readFloat64Values(inputs[0], "Gemm A")
	if err != nil {
		return err
	}
	bValues, bDType, err := readFloat64Values(inputs[1], "Gemm B")
	if err != nil {
		return err
	}
	if bDType != aDType {
		return fmt.Errorf("%w: Gemm input dtypes %s dan %s tidak cocok", errs.ErrUnsupportedDType, aDType, bDType)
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
	if len(aDims) != 2 || len(bDims) != 2 {
		return fmt.Errorf("%w: Gemm hanya mendukung input rank-2, dapat A %v B %v", errs.ErrInvalidArgument, aDims, bDims)
	}
	m, kDim := aDims[0], aDims[1]
	var n int64
	if transB == 0 {
		if bDims[0] != kDim {
			return fmt.Errorf("%w: Gemm dimensi dalam tidak cocok: A %v B %v transB=0", errs.ErrInvalidArgument, aDims, bDims)
		}
		n = bDims[1]
	} else {
		if bDims[1] != kDim {
			return fmt.Errorf("%w: Gemm dimensi dalam tidak cocok: A %v B %v transB=1", errs.ErrInvalidArgument, aDims, bDims)
		}
		n = bDims[0]
	}
	bAt := func(k, col int64) float64 {
		if transB == 0 {
			return bValues[k*n+col]
		}
		return bValues[col*kDim+k]
	}

	var cValues []float64
	var cDims []int64
	if len(inputs) >= 3 && inputs[2] != nil {
		var cDType dtype.DType
		cValues, cDType, err = readFloat64Values(inputs[2], "Gemm C")
		if err != nil {
			return err
		}
		if cDType != aDType {
			return fmt.Errorf("%w: Gemm C dtype %s tidak cocok dengan A %s", errs.ErrUnsupportedDType, cDType, aDType)
		}
		cMeta, err := inputs[2].Metadata()
		if err != nil {
			return err
		}
		cDims = cMeta.Shape().Dims()
		if len(cDims) > 2 {
			return fmt.Errorf("%w: Gemm C rank %d tidak dapat broadcast ke [M,N]", errs.ErrInvalidArgument, len(cDims))
		}
		outDims := []int64{m, n}
		offset := len(outDims) - len(cDims)
		for i, cd := range cDims {
			if cd != 1 && cd != outDims[offset+i] {
				return fmt.Errorf("%w: Gemm C shape %v tidak dapat broadcast ke %v", errs.ErrInvalidArgument, cDims, outDims)
			}
		}
	}

	outValues := make([]float64, m*n)
	for i := int64(0); i < m; i++ {
		for j := int64(0); j < n; j++ {
			var acc float64
			for p := int64(0); p < kDim; p++ {
				acc += aValues[i*kDim+p] * bAt(p, j)
			}
			value := alpha * acc
			if cValues != nil {
				flat := i*n + j
				value += beta * cValues[qopBroadcastIndex(int(flat), []int64{m, n}, cDims)]
			}
			outValues[i*n+j] = value
		}
		if i%256 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
	}
	out, err := e.allocateNamedOutput(node.Outputs[0], aDType, []int64{m, n})
	if err != nil {
		return err
	}
	if err := writeFloat64Values(out, outValues); err != nil {
		return err
	}
	e.values[node.Outputs[0]] = out
	return nil
}

// executeLogSoftmaxNode mengeksekusi LogSoftmax (opset 11+) dengan
// stabilitas numerik log-sum-exp di sepanjang axis.
func (e *ONNXExecutor) executeLogSoftmaxNode(ctx context.Context, node *ONNXNode, inputs []*tensor.Tensor) error {
	if len(inputs) == 0 || inputs[0] == nil {
		return fmt.Errorf("%w: LogSoftmax membutuhkan input data", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	dataTensor := inputs[0]
	values, dt, err := readFloat64Values(dataTensor, "LogSoftmax input")
	if err != nil {
		return err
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
	outValues := make([]float64, len(values))
	if len(dims) == 0 {
		copy(outValues, values)
		// softmax(scalar)=1 -> log = 0 dikurangi nilai input itu sendiri:
		// logSoftmax(x) = x - x = 0.
		if len(outValues) == 1 {
			outValues[0] = 0
		}
	} else {
		strides := make([]int64, len(dims))
		stride := int64(1)
		for i := len(dims) - 1; i >= 0; i-- {
			strides[i] = stride
			stride *= dims[i]
		}
		axisStride := strides[axis]
		axisSize := dims[axis]
		slices := int64(1)
		for i, d := range dims {
			if i != axis {
				slices *= d
			}
		}
		for s := int64(0); s < slices; s++ {
			if s%256 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}
			// Indeks flat awal irisan: sebarkan s ke koordinat non-axis.
			rem := s
			base := int64(0)
			for d := len(dims) - 1; d >= 0; d-- {
				if d == axis {
					continue
				}
				coord := rem % dims[d]
				rem /= dims[d]
				base += coord * strides[d]
			}
			max := math.Inf(-1)
			for j := int64(0); j < axisSize; j++ {
				v := values[base+j*axisStride]
				if j == 0 || v > max {
					max = v
				}
			}
			sum := 0.0
			for j := int64(0); j < axisSize; j++ {
				sum += math.Exp(values[base+j*axisStride] - max)
			}
			logSum := max + math.Log(sum)
			for j := int64(0); j < axisSize; j++ {
				idx := base + j*axisStride
				outValues[idx] = values[idx] - logSum
			}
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
