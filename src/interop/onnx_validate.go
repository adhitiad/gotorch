package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func validateONNXModel(model *ONNXModel) error {
	if model.IRVersion < MinONNXIRVersion || model.IRVersion > MaxONNXIRVersion {
		return fmt.Errorf("%w: ONNX IR version %d is outside [%d,%d]", errs.ErrUnsupportedSerializationVersion, model.IRVersion, MinONNXIRVersion, MaxONNXIRVersion)
	}
	opset, ok := model.Opset(onnxDefaultDomain)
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
	if !ok {
		return fmt.Errorf("%w: ONNX operator %q at opset %d", errs.ErrUnsupportedOperation, node.OpType, opset)
	}
	if mapping.Status == StatusUnsupported {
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
	case "ReduceSum", "ReduceMean", "MatMul", "Gemm", "Reshape", "Transpose",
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
		if hasRank && rank != 2 {
			return fmt.Errorf("%w: MatMul requires rank-2 inputs, got rank %d", errs.ErrUnsupportedOperation, rank)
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
	case "ReduceSum", "ReduceMean":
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
