package interop

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/tensor"
)

func (e *ONNXExecutor) executeNode(ctx context.Context, node *ONNXNode) error {
	// Kumpulkan tensor input yang disejajarkan posisional dengan
	// node.Inputs; input opsional yang kosong menjadi nil agar indeks
	// input dalam operator tetap stabil.
	inputTensors := make([]*tensor.Tensor, len(node.Inputs))
	inputNames := make([]string, len(node.Inputs))
	for i, inputName := range node.Inputs {
		inputNames[i] = inputName
		if inputName == "" {
			continue
		}
		t, ok := e.values[inputName]
		if !ok {
			return fmt.Errorf("%w: input node %q tidak ditemukan", errs.ErrInvalidArgument, inputName)
		}
		inputTensors[i] = t
	}

	// Registry tertutup: domain, operator, dan opset harus terdaftar.
	opset, _ := e.model.Opset(node.Domain)
	entry, isExecutable := LookupExecutableOperator(node.Domain, node.OpType, opset)
	if !isExecutable {
		if node.Domain != onnxDefaultDomain {
			return fmt.Errorf("%w: ONNX domain %q untuk operator %q tidak dapat dieksekusi (registry tertutup hanya domain default)", errs.ErrUnsupportedOperation, node.Domain, node.OpType)
		}
		return fmt.Errorf("%w: operator ONNX %q pada opset %d tidak ada dalam registry eksekusi tertutup", errs.ErrUnsupportedOperation, node.OpType, opset)
	}
	for name := range node.Attributes {
		if !entry.AllowsAttribute(name) {
			return fmt.Errorf("%w: operator %q atribut %q tidak diizinkan oleh registry", errs.ErrUnsupportedOperation, node.OpType, name)
		}
	}
	// Semua kernel executor mengasumsikan sekurang-kurangnya satu output;
	// node tanpa output ditolak di sini sebelum dispatch mana pun
	// menyentuh node.Outputs[0].
	if len(node.Outputs) == 0 {
		return fmt.Errorf("%w: node %q operator %q tidak memiliki output", errs.ErrInvalidArgument, node.Name, node.OpType)
	}

	switch entry.KernelKind {
	case ONNXKernelQDQQuantize:
		return e.executeQuantizeLinear(ctx, node, inputTensors, inputNames)
	case ONNXKernelQDQDequantize:
		return e.executeDequantizeLinear(ctx, node, inputTensors, inputNames)
	case ONNXKernelQOperator:
		switch node.OpType {
		case "DynamicQuantizeLinear":
			return e.executeDynamicQuantizeLinear(ctx, node, inputTensors)
		case "MatMulInteger":
			return e.executeMatMulInteger(ctx, node, inputTensors)
		case "QLinearAdd":
			return e.executeQLinearAdd(ctx, node, inputTensors)
		default:
			return fmt.Errorf("%w: QOperator %q tidak memiliki kernel executor", errs.ErrUnsupportedOperation, node.OpType)
		}
	case ONNXKernelExecutorOp:
		switch node.OpType {
		case "Gemm":
			return e.executeGemmNode(ctx, node, inputTensors)
		case "LogSoftmax":
			return e.executeLogSoftmaxNode(ctx, node, inputTensors)
		case "MaxPool":
			return e.executePoolNode(ctx, node, inputTensors, false)
		case "AveragePool":
			return e.executePoolNode(ctx, node, inputTensors, true)
		case "LayerNorm":
			return e.executeLayerNormNode(ctx, node, inputTensors)
		case "Gelu":
			return e.executeGeluNode(ctx, node, inputTensors)
		case "ReduceMax":
			return e.executeReduceExtremeNode(ctx, node, inputTensors, false)
		case "ReduceMin":
			return e.executeReduceExtremeNode(ctx, node, inputTensors, true)
		default:
			return fmt.Errorf("%w: operator executor %q tidak memiliki kernel executor", errs.ErrUnsupportedOperation, node.OpType)
		}
	case ONNXKernelCompute:
		return e.executeComputeNode(ctx, node, inputTensors, entry)
	default:
		return fmt.Errorf("%w: operator %q jenis kernel tidak dikenal", errs.ErrUnsupportedOperation, node.OpType)
	}
}

func (e *ONNXExecutor) executeComputeNode(ctx context.Context, node *ONNXNode, alignedInputs []*tensor.Tensor, entry ONNXExecutableOp) error {
	if len(node.Outputs) != 1 {
		return fmt.Errorf("%w: operator %q membutuhkan tepat 1 output di subset eksekusi ini, dapat %d", errs.ErrInvalidArgument, node.OpType, len(node.Outputs))
	}

	if entry.ShapeRule == ONNXShapeReduceAxes {
		return e.executeReduceNode(ctx, node, alignedInputs, entry)
	}
	switch entry.ShapeRule {
	case ONNXShapeTranspose:
		return e.executeTransposeNode(ctx, node, alignedInputs, entry)
	case ONNXShapeReshape:
		return e.executeReshapeNode(ctx, node, alignedInputs, entry)
	case ONNXShapeConcat:
		return e.executeConcatNode(ctx, node, alignedInputs, entry)
	case ONNXShapeConv:
		return e.executeConvNode(ctx, node, alignedInputs, entry)
	}
	if entry.ComputeOp == compute.OpSoftmax {
		return e.executeSoftmaxNode(ctx, node, alignedInputs, entry)
	}

	// Input komputasi: hilangkan placeholder input opsional yang kosong.
	var computeInputs []*tensor.Tensor
	for _, t := range alignedInputs {
		if t != nil {
			computeInputs = append(computeInputs, t)
		}
	}
	if len(computeInputs) == 0 {
		return fmt.Errorf("%w: node %q tidak memiliki input", errs.ErrInvalidArgument, node.OpType)
	}

	// Validasi dtype: semua input komputasi harus berbagi satu dtype yang
	// dideklarasikan registry.
	outputDType, err := validateComputeInputDTypes(node, computeInputs, entry)
	if err != nil {
		return err
	}

	outputShape, err := e.inferOutputShape(node, computeInputs, entry)
	if err != nil {
		return err
	}
	// Gate elemen output runtime (bug-hunt C1): bentuk hasil inferensi
	// (mis. broadcast dua input komplementer yang masing-masing sah)
	// harus tunduk pada MaxElements yang sama dengan pemeriksaan
	// parse-time sebelum alokasi output apa pun.
	if err := e.checkOutputElements(outputShape.Dims()); err != nil {
		return err
	}

	outputTensors := make([]*tensor.Tensor, len(node.Outputs))
	for i := range node.Outputs {
		out, err := tensor.NewTensor(outputDType, outputShape.Dims()...)
		if err != nil {
			for j := 0; j < i; j++ {
				_ = outputTensors[j].Close()
			}
			return err
		}
		outputTensors[i] = out
	}

	invocation, cleanup, err := buildComputeInvocation(computeInputs, outputTensors)
	if err != nil {
		for _, out := range outputTensors {
			_ = out.Close()
		}
		return err
	}
	defer cleanup()

	spec := compute.KernelSpec{
		Operation: entry.ComputeOp,
		DType:     outputDType,
		Layout:    tensor.LayoutContiguous,
	}
	if err := e.runCompute(ctx, spec, invocation); err != nil {
		for _, out := range outputTensors {
			_ = out.Close()
		}
		return fmt.Errorf("eksekusi compute %s: %w", entry.ComputeOp, err)
	}

	for i, outputName := range node.Outputs {
		if outputName == "" {
			continue
		}
		e.values[outputName] = outputTensors[i]
	}
	return nil
}

func (e *ONNXExecutor) executeReduceNode(ctx context.Context, node *ONNXNode, alignedInputs []*tensor.Tensor, entry ONNXExecutableOp) error {
	if len(alignedInputs) == 0 || alignedInputs[0] == nil {
		return fmt.Errorf("%w: operator %q membutuhkan input data", errs.ErrInvalidArgument, node.OpType)
	}
	dataTensor := alignedInputs[0]
	axes, keepDims, err := e.resolveReduceAxes(node, alignedInputs)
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
	dims := meta.Shape().Dims()
	if len(axes) == 0 {
		axes = allAxes(len(dims))
	}
	normalizedAxes, err := normalizeReduceAxes(axes, len(dims), node.OpType)
	if err != nil {
		return err
	}

	axisSet := make(map[int]struct{}, len(normalizedAxes))
	for _, ax := range normalizedAxes {
		axisSet[ax] = struct{}{}
	}
	var outDims []int64
	for i, d := range dims {
		if _, reduced := axisSet[i]; reduced {
			if keepDims {
				outDims = append(outDims, 1)
			}
			continue
		}
		outDims = append(outDims, d)
	}
	outShape, err := shape.New(outDims...)
	if err != nil {
		return err
	}

	out, err := tensor.NewTensor(outputDType, outShape.Dims()...)
	if err != nil {
		return err
	}
	invocation, cleanup, err := buildComputeInvocation([]*tensor.Tensor{dataTensor}, []*tensor.Tensor{out})
	if err != nil {
		_ = out.Close()
		return err
	}
	defer cleanup()

	spec := compute.KernelSpec{
		Operation: entry.ComputeOp,
		DType:     outputDType,
		Layout:    tensor.LayoutContiguous,
		Axes:      normalizedAxes,
		KeepDims:  keepDims,
	}
	if err := e.runCompute(ctx, spec, invocation); err != nil {
		_ = out.Close()
		return fmt.Errorf("eksekusi compute %s: %w", entry.ComputeOp, err)
	}
	e.values[node.Outputs[0]] = out
	return nil
}
