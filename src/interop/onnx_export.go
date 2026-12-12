package interop

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func validateExportNode(node ONNXNode, limits ONNXLimits) error {
	if err := validateONNXName(node.Name, limits.MaxStringBytes, "node name", true); err != nil {
		return err
	}
	if err := validateONNXName(node.OpType, limits.MaxStringBytes, "node op_type", false); err != nil {
		return err
	}
	if err := validateONNXName(node.Domain, limits.MaxStringBytes, "node domain", true); err != nil {
		return err
	}
	if node.Domain != onnxDefaultDomain {
		return fmt.Errorf("%w: ONNX domain %q", errs.ErrUnsupportedOperation, node.Domain)
	}
	if len(node.Inputs) > limits.MaxInputs {
		return resourceCountLimit("onnx_node_inputs", len(node.Inputs), limits.MaxInputs)
	}
	if len(node.Outputs) > limits.MaxOutputs {
		return resourceCountLimit("onnx_node_outputs", len(node.Outputs), limits.MaxOutputs)
	}
	if len(node.Outputs) == 0 {
		return fmt.Errorf("%w: ONNX node %q has no output", errs.ErrInvalidArgument, node.Name)
	}
	if len(node.Attributes) > limits.MaxAttributes {
		return resourceCountLimit("onnx_attributes", len(node.Attributes), limits.MaxAttributes)
	}
	if err := validateUniqueStrings(node.Inputs, limits.MaxStringBytes, "node input", true); err != nil {
		return err
	}
	if err := validateUniqueStrings(node.Outputs, limits.MaxStringBytes, "node output", false); err != nil {
		return err
	}
	for name, attribute := range node.Attributes {
		if name != attribute.Name {
			return fmt.Errorf("%w: node attribute key %q has name %q", errs.ErrInvalidArgument, name, attribute.Name)
		}
		if err := validateONNXName(attribute.Name, limits.MaxStringBytes, "attribute name", false); err != nil {
			return err
		}
		if len(attribute.Ints) > limits.MaxAttributes || len(attribute.Floats) > limits.MaxAttributes {
			return resourceCountLimit("onnx_attribute_values", len(attribute.Ints)+len(attribute.Floats), limits.MaxAttributes)
		}
		switch attribute.Kind {
		case ONNXAttributeInt, ONNXAttributeFloat, ONNXAttributeString, ONNXAttributeInts, ONNXAttributeFloats:
		default:
			return fmt.Errorf("%w: ONNX attribute %q has unknown kind %d", errs.ErrInvalidArgument, name, attribute.Kind)
		}
	}
	return nil
}

func onnxDTypeCode(value dtype.DType) (uint64, error) {
	switch value {
	case dtype.Float32:
		return 1, nil
	case dtype.Uint8:
		return 2, nil
	case dtype.Int8:
		return 3, nil
	case dtype.Uint16:
		return 4, nil
	case dtype.Int16:
		return 5, nil
	case dtype.Int32:
		return 6, nil
	case dtype.Int64:
		return 7, nil
	case dtype.Bool:
		return 9, nil
	case dtype.Float16:
		return 10, nil
	case dtype.Float64:
		return 11, nil
	case dtype.Uint32:
		return 12, nil
	case dtype.Uint64:
		return 13, nil
	case dtype.BFloat16:
		return 16, nil
	default:
		return 0, fmt.Errorf("%w: ONNX dtype %s", errs.ErrUnsupportedDType, value)
	}
}

func encodeONNXValueInfo(info ONNXValueInfo) ([]byte, error) {
	code, err := onnxDTypeCode(info.DType)
	if err != nil {
		return nil, err
	}
	tensorType := pbAppendVarint(nil, 1, code)
	shape := make([]byte, 0)
	for _, dim := range info.Shape {
		if dim < 0 {
			shape = pbAppendBytes(shape, 1, pbAppendString(nil, 2, "?"))
			continue
		}
		shape = pbAppendBytes(shape, 1, pbAppendInt64(nil, 1, dim))
	}
	tensorType = pbAppendBytes(tensorType, 2, shape)
	typeProto := pbAppendBytes(nil, 1, tensorType)
	result := pbAppendString(nil, 1, info.Name)
	return pbAppendBytes(result, 2, typeProto), nil
}

func encodeONNXAttribute(attribute ONNXAttribute) []byte {
	const (
		attributeFloat  = 1
		attributeInt    = 2
		attributeString = 3
		attributeFloats = 6
		attributeInts   = 7
	)
	result := pbAppendString(nil, 1, attribute.Name)
	switch attribute.Kind {
	case ONNXAttributeInt:
		result = pbAppendInt64(result, 3, attribute.Int)
		result = pbAppendVarint(result, 20, attributeInt)
	case ONNXAttributeFloat:
		result = pbAppendFixed32(result, 2, attribute.Float)
		result = pbAppendVarint(result, 20, attributeFloat)
	case ONNXAttributeString:
		result = pbAppendString(result, 4, attribute.Text)
		result = pbAppendVarint(result, 20, attributeString)
	case ONNXAttributeInts:
		result = pbAppendPackedInt64s(result, 7, attribute.Ints)
		result = pbAppendVarint(result, 20, attributeInts)
	case ONNXAttributeFloats:
		result = pbAppendPackedFloat32s(result, 8, attribute.Floats)
		result = pbAppendVarint(result, 20, attributeFloats)
	}
	return result
}

func encodeONNXNode(node ONNXNode) []byte {
	result := pbAppendString(nil, 1, node.Name)
	for _, input := range node.Inputs {
		result = pbAppendString(result, 2, input)
	}
	for _, output := range node.Outputs {
		result = pbAppendString(result, 3, output)
	}
	if node.Domain != "" {
		result = pbAppendString(result, 4, node.Domain)
	}
	result = pbAppendString(result, 5, node.OpType)
	names := make([]string, 0, len(node.Attributes))
	for name := range node.Attributes {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		result = pbAppendBytes(result, 6, encodeONNXAttribute(node.Attributes[name]))
	}
	return result
}

func encodeONNXTensor(name string, value *tensor.Tensor) ([]byte, error) {
	metadata, err := value.Metadata()
	if err != nil {
		return nil, err
	}
	code, err := onnxDTypeCode(metadata.DType())
	if err != nil {
		return nil, err
	}
	raw, err := encodeSafetensorsTensor(value, metadata.DType())
	if err != nil {
		return nil, err
	}
	result := make([]byte, 0)
	for _, dim := range metadata.Shape().Dims() {
		result = pbAppendInt64(result, 1, dim)
	}
	result = pbAppendVarint(result, 2, code)
	result = pbAppendString(result, 4, name)
	result = pbAppendBytes(result, 5, raw)
	return result, nil
}

func encodeONNXGraph(model *ONNXModel) ([]byte, error) {
	limits := model.limits
	result := make([]byte, 0)
	for _, node := range model.Nodes {
		encoded := encodeONNXNode(node)
		if err := checkONNXMessageSize("node", len(encoded), limits.MaxMessageBytes); err != nil {
			return nil, err
		}
		result = pbAppendBytes(result, 1, encoded)
	}
	result = pbAppendString(result, 2, model.Name)
	for _, name := range model.InitializerNames() {
		encoded, err := encodeONNXTensor(name, model.initializers[name])
		if err != nil {
			return nil, err
		}
		if err := checkONNXMessageSize("tensor", len(encoded), limits.MaxMessageBytes); err != nil {
			return nil, err
		}
		result = pbAppendBytes(result, 5, encoded)
	}
	for _, name := range intermediateONNXValues(model) {
		encoded, err := encodeONNXValueInfo(ONNXValueInfo{Name: name, DType: model.types[name], Shape: model.shapes[name]})
		if err != nil {
			return nil, err
		}
		result = pbAppendBytes(result, 10, encoded)
	}
	for _, info := range model.Inputs {
		encoded, err := encodeONNXValueInfo(info)
		if err != nil {
			return nil, err
		}
		result = pbAppendBytes(result, 11, encoded)
	}
	for _, info := range model.Outputs {
		encoded, err := encodeONNXValueInfo(info)
		if err != nil {
			return nil, err
		}
		result = pbAppendBytes(result, 12, encoded)
	}
	if err := checkONNXMessageSize("graph", len(result), limits.MaxMessageBytes); err != nil {
		return nil, err
	}
	return result, nil
}

func intermediateONNXValues(model *ONNXModel) []string {
	declared := make(map[string]struct{}, len(model.Inputs)+len(model.Outputs)+len(model.initializers))
	for _, info := range model.Inputs {
		declared[info.Name] = struct{}{}
	}
	for _, info := range model.Outputs {
		declared[info.Name] = struct{}{}
	}
	for name := range model.initializers {
		declared[name] = struct{}{}
	}
	names := make([]string, 0)
	for name := range model.shapes {
		if _, ok := declared[name]; !ok {
			names = append(names, name)
		}
	}
	sort.Strings(names)
	return names
}

func checkONNXMessageSize(label string, size, limit int) error {
	if size > limit {
		return &ResourceLimitError{
			Limit: "onnx_" + label + "_bytes", Actual: int64(size), Allowed: int64(limit),
		}
	}
	return nil
}

// marshalSnapshotLocked menyalin struktur model untuk serialisasi
// di bawah read-lock. Pemanggil wajib memegang setidaknya
// read-lock m.mu. Tensor initializer dibagi (pointer sama);
// encode hanya membacanya lewat API tensor yang tersinkronisasi.
func (m *ONNXModel) marshalSnapshotLocked() *ONNXModel {
	snapshot := &ONNXModel{
		IRVersion:    m.IRVersion,
		Opsets:       make(map[string]int64, len(m.Opsets)),
		Name:         m.Name,
		initializers: make(map[string]*tensor.Tensor, len(m.initializers)),
		shapes:       make(map[string][]int64, len(m.shapes)),
		types:        make(map[string]dtype.DType, len(m.types)),
		limits:       m.limits,
	}
	for domain, version := range m.Opsets {
		snapshot.Opsets[domain] = version
	}
	for _, info := range m.Inputs {
		snapshot.Inputs = append(snapshot.Inputs, info.Clone())
	}
	for _, info := range m.Outputs {
		snapshot.Outputs = append(snapshot.Outputs, info.Clone())
	}
	for i := range m.Nodes {
		snapshot.Nodes = append(snapshot.Nodes, m.Nodes[i].Clone())
	}
	for name, value := range m.initializers {
		snapshot.initializers[name] = value
	}
	for name, shape := range m.shapes {
		snapshot.shapes[name] = append([]int64(nil), shape...)
	}
	for name, dt := range m.types {
		snapshot.types[name] = dt
	}
	return snapshot
}

// MarshalONNX mengserialisasi graph menjadi ModelProto protobuf yang tervalidasi.
func MarshalONNX(model *ONNXModel) ([]byte, error) {
	if model == nil {
		return nil, fmt.Errorf("%w: nil ONNX model", errs.ErrInvalidArgument)
	}
	if err := model.Validate(); err != nil {
		return nil, err
	}
	// Snapshot di bawah satu read-lock, lalu encode klonnya tanpa
	// lock apa pun: encodeONNXGraph memanggil getter publik yang
	// me-read-lock lagi, dan read-lock rekursif deadlock begitu
	// writer (Close) mengantre di tengahnya (regresi D1-1).
	model.mu.RLock()
	if model.closed {
		model.mu.RUnlock()
		return nil, fmt.Errorf("%w: ONNX model is closed", errs.ErrInvalidState)
	}
	snapshot := model.marshalSnapshotLocked()
	model.mu.RUnlock()
	if len(snapshot.Outputs) == 0 {
		return nil, fmt.Errorf("%w: ONNX graph has no output", errs.ErrInvalidSerialization)
	}
	domains := make([]string, 0, len(snapshot.Opsets))
	for domain := range snapshot.Opsets {
		domains = append(domains, domain)
	}
	sort.Strings(domains)
	result := pbAppendInt64(nil, 1, snapshot.IRVersion)
	for _, domain := range domains {
		version := snapshot.Opsets[domain]
		if domain == onnxDefaultDomain && (version < MinONNXOpset || version > MaxONNXOpset) {
			return nil, fmt.Errorf("%w: default opset %d", errs.ErrUnsupportedSerializationVersion, version)
		}
		entry := pbAppendString(nil, 1, domain)
		entry = pbAppendInt64(entry, 2, version)
		if err := checkONNXMessageSize("opset", len(entry), snapshot.limits.MaxMessageBytes); err != nil {
			return nil, err
		}
		result = pbAppendBytes(result, 2, entry)
	}
	graph, err := encodeONNXGraph(snapshot)
	if err != nil {
		return nil, err
	}
	result = pbAppendBytes(result, 7, graph)
	if err := checkONNXMessageSize("file", len(result), int(snapshot.limits.MaxFileBytes)); err != nil {
		return nil, err
	}
	return result, nil
}

// ExportONNX menulis ModelProto ke path secara atomik.
func ExportONNX(path string, model *ONNXModel) error {
	data, err := MarshalONNX(model)
	if err != nil {
		return err
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("create ONNX dir: %w", err)
	}
	if err := writeBytesAtomically(path, data); err != nil {
		return fmt.Errorf("write ONNX file: %w", err)
	}
	return nil
}
