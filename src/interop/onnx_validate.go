package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/tensor"
)

func validateONNXModel(model *ONNXModel) error {
	// Model hasil struct-literal publik mungkin tidak memiliki map
	// cache types/shapes; inisialisasi lazy agar pendaftaran output
	// di bawah tidak panic pada assignment ke nil map.
	if model.types == nil {
		model.types = make(map[string]dtype.DType)
	}
	if model.shapes == nil {
		model.shapes = make(map[string][]int64)
	}
	if model.IRVersion < MinONNXIRVersion || model.IRVersion > MaxONNXIRVersion {
		return fmt.Errorf("%w: ONNX IR version %d is outside [%d,%d]", errs.ErrUnsupportedSerializationVersion, model.IRVersion, MinONNXIRVersion, MaxONNXIRVersion)
	}
	// Tanpa lock baru: pemanggil publik Validate() sudah memegang
	// write lock; jalur parse memakai model yang belum terpublikasi.
	opset, ok := model.opsetLocked(onnxDefaultDomain)
	if !ok {
		return fmt.Errorf("%w: ONNX graph has no default-domain opset import", errs.ErrInvalidSerialization)
	}
	produced := make(map[string]struct{}, len(model.Inputs)+len(model.initializers)+len(model.Nodes))
	for _, info := range model.Inputs {
		if err := validateONNXValueInfo(info, model.limits); err != nil {
			return fmt.Errorf("input %q: %w", info.Name, err)
		}
		if _, duplicate := produced[info.Name]; duplicate {
			return fmt.Errorf("%w: duplicate ONNX graph value %q", errs.ErrInvalidSerialization, info.Name)
		}
		produced[info.Name] = struct{}{}
	}
	for name := range model.initializers {
		if _, duplicate := produced[name]; duplicate {
			return fmt.Errorf("%w: initializer %q redefines a graph input", errs.ErrInvalidSerialization, name)
		}
		if err := validateONNXShape(model.shapes[name], model.limits); err != nil {
			return fmt.Errorf("initializer %q: %w", name, err)
		}
		produced[name] = struct{}{}
	}
	for index := range model.Nodes {
		node := &model.Nodes[index]
		if err := validateONNXNode(node, opset, produced, model); err != nil {
			return fmt.Errorf("node %q: %w", node.Name, err)
		}
		for _, output := range node.Outputs {
			produced[output] = struct{}{}
		}
	}
	for _, info := range model.Outputs {
		if err := validateONNXValueInfo(info, model.limits); err != nil {
			return fmt.Errorf("output %q: %w", info.Name, err)
		}
		if _, ok := produced[info.Name]; !ok {
			return fmt.Errorf("%w: ONNX graph output %q is not produced", errs.ErrInvalidSerialization, info.Name)
		}
	}
	return nil
}

func validateONNXValueInfo(info ONNXValueInfo, limits ONNXLimits) error {
	if !onnxDTypeSupported(info.DType) {
		return fmt.Errorf("%w: ONNX dtype %s", errs.ErrUnsupportedDType, info.DType)
	}
	return validateONNXShape(info.Shape, limits)
}

func validateONNXShape(shape []int64, limits ONNXLimits) error {
	if len(shape) > limits.MaxDims {
		return resourceCountLimit("onnx_dims", len(shape), limits.MaxDims)
	}
	elements, overflow := checkedTensorElements(shape, limits.MaxElements)
	if overflow {
		return &ResourceLimitError{Limit: "onnx_elements", Actual: -1, Allowed: limits.MaxElements}
	}
	_ = elements
	return nil
}

func onnxDTypeSupported(value dtype.DType) bool {
	switch value {
	case dtype.Bool, dtype.Int8, dtype.Int16, dtype.Int32, dtype.Int64,
		dtype.Uint8, dtype.Uint16, dtype.Uint32, dtype.Uint64,
		dtype.Float16, dtype.BFloat16, dtype.Float32, dtype.Float64:
		return true
	default:
		return false
	}
}

func validateONNXNode(node *ONNXNode, opset int64, produced map[string]struct{}, model *ONNXModel) error {
	if node.Domain != onnxDefaultDomain {
		return fmt.Errorf("%w: ONNX domain %q for operator %q", errs.ErrUnsupportedOperation, node.Domain, node.OpType)
	}
	mapping, ok := LookupOperator(node.OpType, opset)
	registryEntry, isExecutable := LookupExecutableOperator(node.Domain, node.OpType, opset)
	if !ok && !isExecutable {
		return fmt.Errorf("%w: ONNX operator %q at opset %d", errs.ErrUnsupportedOperation, node.OpType, opset)
	}
	if ok && mapping.Status == StatusUnsupported {
		return fmt.Errorf("%w: ONNX operator %q is explicitly unsupported", errs.ErrUnsupportedOperation, node.OpType)
	}
	for _, input := range node.Inputs {
		if input == "" {
			continue
		}
		if _, ok := produced[input]; !ok {
			return fmt.Errorf("%w: operator %q input %q is not defined", errs.ErrInvalidSerialization, node.OpType, input)
		}
	}
	for _, output := range node.Outputs {
		if _, exists := produced[output]; exists {
			return fmt.Errorf("%w: operator %q redefines %q", errs.ErrInvalidSerialization, node.OpType, output)
		}
	}
	if !ok {
		// Operator hanya ada di registry eksekusi tertutup (QDQ/QOperator):
		// validasi atribut dan daftarkan dtype/bentuk output dari registry.
		return registerExecutableNodeOutputs(node, model, registryEntry)
	}
	operationDType, known := nodeInputDType(node, model)
	if known {
		if err := ValidateOperator(node.OpType, opset, operationDType); err != nil {
			return err
		}
	}
	if err := validateONNXNodeAttrs(node, model); err != nil {
		return err
	}
	node.GoTorchOp = mapping.GoTorchOp
	node.Status = StatusExperimental
	for _, output := range node.Outputs {
		if _, exists := model.types[output]; exists {
			continue
		}
		if known {
			model.types[output] = operationDType
		}
		if known && onnxPreservesShape(node.OpType) {
			if shape, ok := onnxFirstKnownShape(node, model); ok {
				model.shapes[output] = shape
			}
		}
	}
	return nil
}

func onnxPreservesShape(op string) bool {
	switch op {
	case "ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin", "MatMul", "Gemm", "Reshape", "Transpose",
		"Concat", "Conv", "MaxPool", "AveragePool", "LayerNorm":
		return false
	default:
		return true
	}
}

func onnxFirstKnownShape(node *ONNXNode, model *ONNXModel) ([]int64, bool) {
	for _, input := range node.Inputs {
		if shape, ok := model.shapes[input]; ok {
			return append([]int64(nil), shape...), true
		}
	}
	return nil, false
}

func nodeInputDType(node *ONNXNode, model *ONNXModel) (dtype.DType, bool) {
	for _, input := range node.Inputs {
		if input == "" {
			continue
		}
		if value, ok := model.types[input]; ok {
			return value, true
		}
	}
	return dtype.Invalid, false
}

func validateONNXNodeAttrs(node *ONNXNode, model *ONNXModel) error {
	rank, hasRank := onnxInputRank(node, model)
	switch node.OpType {
	case "MatMul":
		if hasRank && rank < 2 {
			return fmt.Errorf("%w: MatMul requires rank>=2 inputs, got rank %d", errs.ErrUnsupportedOperation, rank)
		}
	case "Gemm":
		if hasRank && rank != 2 {
			return fmt.Errorf("%w: Gemm requires rank-2 inputs, got rank %d", errs.ErrUnsupportedOperation, rank)
		}
		if attributeInt(node, "transA") != 0 {
			return fmt.Errorf("%w: Gemm transA=true", errs.ErrUnsupportedOperation)
		}
	case "Conv", "MaxPool":
		if hasRank && rank != 4 {
			return fmt.Errorf("%w: %s requires rank-4 inputs, got rank %d", errs.ErrUnsupportedOperation, node.OpType, rank)
		}
	case "AveragePool":
		if hasRank && rank != 4 {
			return fmt.Errorf("%w: AveragePool requires rank-4 inputs, got rank %d", errs.ErrUnsupportedOperation, rank)
		}
		if attributeInt(node, "count_include_pad") != 0 {
			return fmt.Errorf("%w: AveragePool count_include_pad=true", errs.ErrUnsupportedOperation)
		}
	case "Reshape":
		if attributeInt(node, "allowzero") != 0 {
			return fmt.Errorf("%w: Reshape allowzero=true", errs.ErrUnsupportedOperation)
		}
	case "Gelu":
		if text := attributeText(node, "approximate"); text != "" && text != "none" {
			return fmt.Errorf("%w: Gelu approximate=%q", errs.ErrUnsupportedOperation, text)
		}
	case "ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin":
		if len(node.Inputs) < 2 || node.Inputs[1] == "" {
			return fmt.Errorf("%w: %s requires a constant axes input", errs.ErrUnsupportedOperation, node.OpType)
		}
	}
	return nil
}

func onnxInputRank(node *ONNXNode, model *ONNXModel) (int, bool) {
	if len(node.Inputs) == 0 || node.Inputs[0] == "" {
		return 0, false
	}
	shape, ok := model.shapes[node.Inputs[0]]
	if !ok {
		return 0, false
	}
	return len(shape), true
}

func attributeInt(node *ONNXNode, name string) int64 {
	attribute, ok := node.Attributes[name]
	if !ok || (attribute.Kind != ONNXAttributeInt && attribute.Kind != ONNXAttributeInts) {
		return 0
	}
	if attribute.Kind == ONNXAttributeInt {
		return attribute.Int
	}
	if len(attribute.Ints) == 0 {
		return 0
	}
	return attribute.Ints[0]
}

func attributeText(node *ONNXNode, name string) string {
	attribute, ok := node.Attributes[name]
	if !ok || attribute.Kind != ONNXAttributeString {
		return ""
	}
	return attribute.Text
}

// registerExecutableNodeOutputs memvalidasi atribut terhadap registry
// tertutup dan mendaftarkan dtype/bentuk output untuk operator yang hanya
// ada di registry eksekusi (QDQ/QOperator). Node.GoTorchOp dicatat sebagai
// nama kernel registry agar pengimpor tahu jalur eksekusinya.
func registerExecutableNodeOutputs(node *ONNXNode, model *ONNXModel, entry ONNXExecutableOp) error {
	for name := range node.Attributes {
		if !entry.AllowsAttribute(name) {
			return fmt.Errorf("%w: operator %q attribute %q is not allowed", errs.ErrUnsupportedOperation, node.OpType, name)
		}
	}
	knownType := func(index int) (dtype.DType, bool) {
		if index < 0 || index >= len(node.Inputs) || node.Inputs[index] == "" {
			return dtype.Invalid, false
		}
		value, ok := model.types[node.Inputs[index]]
		return value, ok
	}
	knownShape := func(index int) ([]int64, bool) {
		if index < 0 || index >= len(node.Inputs) || node.Inputs[index] == "" {
			return nil, false
		}
		dims, ok := model.shapes[node.Inputs[index]]
		return dims, ok
	}
	setOutput := func(index int, dt dtype.DType, dims []int64, dimsKnown bool) {
		if index < 0 || index >= len(node.Outputs) {
			return
		}
		output := node.Outputs[index]
		if _, exists := model.types[output]; exists {
			return
		}
		model.types[output] = dt
		if dimsKnown {
			model.shapes[output] = append([]int64(nil), dims...)
		}
	}

	switch entry.KernelKind {
	case ONNXKernelQDQQuantize:
		if dt, known := knownType(0); known && dt != dtype.Float32 {
			return fmt.Errorf("%w: QuantizeLinear input dtype %s", errs.ErrUnsupportedDType, dt)
		}
		outType := dtype.Int8
		if dt, known := knownType(2); known {
			if dt != dtype.Int8 && dt != dtype.Uint8 {
				return fmt.Errorf("%w: QuantizeLinear zero_point dtype %s", errs.ErrUnsupportedDType, dt)
			}
			outType = dt
		}
		dims, dimsKnown := knownShape(0)
		setOutput(0, outType, dims, dimsKnown)
	case ONNXKernelQDQDequantize:
		if dt, known := knownType(0); known && dt != dtype.Int8 && dt != dtype.Uint8 {
			return fmt.Errorf("%w: DequantizeLinear input dtype %s", errs.ErrUnsupportedDType, dt)
		}
		dims, dimsKnown := knownShape(0)
		setOutput(0, dtype.Float32, dims, dimsKnown)
	case ONNXKernelQOperator:
		switch node.OpType {
		case "DynamicQuantizeLinear":
			if dt, known := knownType(0); known && dt != dtype.Float32 {
				return fmt.Errorf("%w: DynamicQuantizeLinear input dtype %s", errs.ErrUnsupportedDType, dt)
			}
			dims, dimsKnown := knownShape(0)
			setOutput(0, dtype.Uint8, dims, dimsKnown)
			setOutput(1, dtype.Float32, []int64{}, true)
			setOutput(2, dtype.Uint8, []int64{}, true)
		case "MatMulInteger":
			for i := 0; i < 2; i++ {
				if dt, known := knownType(i); known && dt != dtype.Int8 {
					return fmt.Errorf("%w: MatMulInteger input %d dtype %s", errs.ErrUnsupportedDType, i, dt)
				}
			}
			aDims, aKnown := knownShape(0)
			bDims, bKnown := knownShape(1)
			if aKnown && bKnown {
				if len(aDims) != 2 || len(bDims) != 2 {
					return fmt.Errorf("%w: MatMulInteger requires rank-2 inputs", errs.ErrUnsupportedOperation)
				}
				if aDims[1] != bDims[0] {
					return fmt.Errorf("%w: MatMulInteger dimensions %d and %d do not match", errs.ErrInvalidSerialization, aDims[1], bDims[0])
				}
				setOutput(0, dtype.Int32, []int64{aDims[0], bDims[1]}, true)
			} else {
				setOutput(0, dtype.Int32, nil, false)
			}
		case "QLinearAdd":
			aType, aKnown := knownType(0)
			bType, bKnown := knownType(1)
			if aKnown && aType != dtype.Int8 && aType != dtype.Uint8 {
				return fmt.Errorf("%w: QLinearAdd input A dtype %s", errs.ErrUnsupportedDType, aType)
			}
			if bKnown && bType != dtype.Int8 && bType != dtype.Uint8 {
				return fmt.Errorf("%w: QLinearAdd input B dtype %s", errs.ErrUnsupportedDType, bType)
			}
			if aKnown && bKnown && aType != bType {
				return fmt.Errorf("%w: QLinearAdd inputs A and B dtypes %s and %s differ", errs.ErrInvalidSerialization, aType, bType)
			}
			outType := dtype.Int8
			if aKnown {
				outType = aType
			}
			if dt, known := knownType(7); known {
				if dt != dtype.Int8 && dt != dtype.Uint8 {
					return fmt.Errorf("%w: QLinearAdd c_zero_point dtype %s", errs.ErrUnsupportedDType, dt)
				}
				outType = dt
			}
			aDims, aDimsKnown := knownShape(0)
			bDims, bDimsKnown := knownShape(1)
			if aDimsKnown && bDimsKnown {
				aShape, err := shape.New(aDims...)
				if err != nil {
					return err
				}
				bShape, err := shape.New(bDims...)
				if err != nil {
					return err
				}
				broadcast, err := tensor.BroadcastShapes(aShape, bShape)
				if err != nil {
					return err
				}
				setOutput(0, outType, broadcast.Dims(), true)
			} else {
				setOutput(0, outType, nil, false)
			}
		default:
			return fmt.Errorf("%w: ONNX operator %q has no registered parser output rule", errs.ErrUnsupportedOperation, node.OpType)
		}
	default:
		return fmt.Errorf("%w: ONNX operator %q kernel kind %s has no registered parser output rule", errs.ErrUnsupportedOperation, node.OpType, entry.KernelKind)
	}

	node.GoTorchOp = entry.KernelName
	node.Status = StatusExperimental
	return nil
}
