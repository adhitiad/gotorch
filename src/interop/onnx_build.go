package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// NewONNXModel membuat graph ONNX kosong dengan satu opset domain default.
func NewONNXModel(irVersion, opset int64, name string) (*ONNXModel, error) {
	limits := DefaultONNXLimits()
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	if irVersion < MinONNXIRVersion || irVersion > MaxONNXIRVersion {
		return nil, fmt.Errorf("%w: ONNX IR version %d", errs.ErrUnsupportedSerializationVersion, irVersion)
	}
	if opset < MinONNXOpset || opset > MaxONNXOpset {
		return nil, fmt.Errorf("%w: default opset %d", errs.ErrUnsupportedSerializationVersion, opset)
	}
	if err := validateONNXName(name, limits.MaxStringBytes, "graph name", true); err != nil {
		return nil, err
	}
	return &ONNXModel{
		IRVersion:    irVersion,
		Opsets:       map[string]int64{onnxDefaultDomain: opset},
		Name:         name,
		Nodes:        make([]ONNXNode, 0),
		initializers: make(map[string]*tensor.Tensor),
		shapes:       make(map[string][]int64),
		types:        make(map[string]dtype.DType),
		limits:       limits,
	}, nil
}

// SetLimits mengganti batas yang dipakai validasi dan serialisasi graph.
func (m *ONNXModel) SetLimits(limits ONNXLimits) error {
	if m == nil {
		return fmt.Errorf("%w: nil ONNX model", errs.ErrInvalidArgument)
	}
	if err := limits.Validate(); err != nil {
		return err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return fmt.Errorf("%w: ONNX model is closed", errs.ErrInvalidState)
	}
	m.limits = limits
	return nil
}

// AddInput mendaftarkan input graph beserta dtype dan bentuknya.
func (m *ONNXModel) AddInput(info ONNXValueInfo) error {
	if m == nil {
		return fmt.Errorf("%w: nil ONNX model", errs.ErrInvalidArgument)
	}
	return m.addValueInfo(info, &m.Inputs, "input")
}

// AddOutput mendaftarkan output graph beserta dtype dan bentuknya.
func (m *ONNXModel) AddOutput(info ONNXValueInfo) error {
	if m == nil {
		return fmt.Errorf("%w: nil ONNX model", errs.ErrInvalidArgument)
	}
	return m.addValueInfo(info, &m.Outputs, "output")
}

// AddValueInfo mendaftarkan nilai antara agar validasi dan ekspor mengetahui tipe dan bentuknya.
func (m *ONNXModel) AddValueInfo(info ONNXValueInfo) error {
	if m == nil {
		return fmt.Errorf("%w: nil ONNX model", errs.ErrInvalidArgument)
	}
	return m.addValueInfo(info, nil, "value")
}

func (m *ONNXModel) addValueInfo(info ONNXValueInfo, destination *[]ONNXValueInfo, label string) error {
	if m == nil {
		return fmt.Errorf("%w: nil ONNX model", errs.ErrInvalidArgument)
	}
	// Seluruh akses map types/shapes/initializers dan limits di
	// bawah write lock: Close konkuren menguras map yang sama
	// (regresi D1-1). Batas maksimum dipilih di sini dari limits
	// yang sama agar tidak ada pembacaan limits tanpa lock.
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return fmt.Errorf("%w: ONNX model is closed", errs.ErrInvalidState)
	}
	if m.shapes == nil || m.types == nil {
		return fmt.Errorf("%w: ONNX value maps are not initialized", errs.ErrInvalidState)
	}
	max := m.limits.MaxNodes
	switch {
	case destination == &m.Inputs:
		max = m.limits.MaxInputs
	case destination == &m.Outputs:
		max = m.limits.MaxOutputs
	}
	info = info.Clone()
	if err := validateONNXName(info.Name, m.limits.MaxStringBytes, label+" name", false); err != nil {
		return err
	}
	if !onnxDTypeSupported(info.DType) {
		return fmt.Errorf("%w: ONNX %s dtype %s", errs.ErrUnsupportedDType, label, info.DType)
	}
	if len(info.Shape) > m.limits.MaxDims {
		return resourceCountLimit("onnx_dims", len(info.Shape), m.limits.MaxDims)
	}
	for _, dim := range info.Shape {
		if dim < 0 {
			return fmt.Errorf("%w: ONNX %s %q has an unknown dimension", errs.ErrInvalidArgument, label, info.Name)
		}
	}
	if _, overflow := checkedTensorElements(info.Shape, m.limits.MaxElements); overflow {
		return &ResourceLimitError{Limit: "onnx_elements", Actual: -1, Allowed: m.limits.MaxElements}
	}
	_, exists := m.types[info.Name]
	initializerOutput := destination != nil && destination == &m.Outputs && m.initializers[info.Name] != nil
	if exists && !initializerOutput {
		return fmt.Errorf("%w: duplicate ONNX value %q", errs.ErrInvalidArgument, info.Name)
	}
	if exists && (m.types[info.Name] != info.DType || !sameONNXShape(m.shapes[info.Name], info.Shape)) {
		return fmt.Errorf("%w: output %q disagrees with its initializer", errs.ErrInvalidArgument, info.Name)
	}
	if destination != nil && len(*destination) >= max {
		return resourceCountLimit("onnx_"+label+"s", len(*destination)+1, max)
	}
	info.ShapeKnown = true
	if !exists {
		m.shapes[info.Name] = info.Shape
		m.types[info.Name] = info.DType
	}
	if destination != nil {
		*destination = append(*destination, info)
	}
	return nil
}

func sameONNXShape(left, right []int64) bool {
	if len(left) != len(right) {
		return false
	}
	for i := range left {
		if left[i] != right[i] {
			return false
		}
	}
	return true
}

// SetInitializer menyimpan salinan tensor sebagai initializer graph.
func (m *ONNXModel) SetInitializer(name string, value *tensor.Tensor) error {
	if m == nil || value == nil {
		return fmt.Errorf("%w: nil ONNX model or initializer", errs.ErrInvalidArgument)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return fmt.Errorf("%w: ONNX model is closed", errs.ErrInvalidState)
	}
	if err := validateONNXName(name, m.limits.MaxStringBytes, "initializer name", false); err != nil {
		return err
	}
	metadata, err := value.Metadata()
	if err != nil {
		return err
	}
	if !onnxDTypeSupported(metadata.DType()) {
		return fmt.Errorf("%w: ONNX initializer dtype %s", errs.ErrUnsupportedDType, metadata.DType())
	}
	shape := metadata.Shape().Dims()
	if err := validateONNXShape(shape, m.limits); err != nil {
		return fmt.Errorf("initializer %q: %w", name, err)
	}
	if _, exists := m.types[name]; exists {
		return fmt.Errorf("%w: duplicate ONNX value %q", errs.ErrInvalidArgument, name)
	}
	if len(m.initializers) >= m.limits.MaxTensors {
		return resourceCountLimit("onnx_tensors", len(m.initializers)+1, m.limits.MaxTensors)
	}
	copied, err := value.Copy()
	if err != nil {
		return err
	}
	if previous, exists := m.initializers[name]; exists {
		_ = previous.Close()
		delete(m.initializers, name)
	}
	m.initializers[name] = copied
	m.shapes[name] = shape
	m.types[name] = metadata.DType()
	return nil
}

// AddNode menambahkan node yang sudah dipetakan ke operasi GoTorch pada opset graph.
func (m *ONNXModel) AddNode(node ONNXNode) error {
	if m == nil {
		return fmt.Errorf("%w: nil ONNX model", errs.ErrInvalidArgument)
	}
	opset, ok := m.Opset(onnxDefaultDomain)
	if !ok {
		return fmt.Errorf("%w: ONNX graph has no default-domain opset", errs.ErrInvalidSerialization)
	}
	mapping, ok := LookupOperator(node.OpType, opset)
	if !ok {
		return fmt.Errorf("%w: ONNX operator %q at opset %d", errs.ErrUnsupportedOperation, node.OpType, opset)
	}
	if mapping.Status == StatusUnsupported || node.Status == StatusUnsupported {
		return fmt.Errorf("%w: ONNX operator %q", errs.ErrUnsupportedOperation, node.OpType)
	}
	if node.GoTorchOp != "" && node.GoTorchOp != mapping.GoTorchOp {
		return fmt.Errorf("%w: node %q maps to %q, want %q", errs.ErrInvalidArgument, node.Name, node.GoTorchOp, mapping.GoTorchOp)
	}
	// Sisanya membaca/menulis map model (initializers/types/limits)
	// dan slice Nodes: di bawah write lock agar Close konkuren
	// tidak menguras map di tengah jalan (regresi D1-1).
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return fmt.Errorf("%w: ONNX model is closed", errs.ErrInvalidState)
	}
	if m.Nodes == nil || m.initializers == nil {
		return fmt.Errorf("%w: ONNX model maps are not initialized", errs.ErrInvalidState)
	}
	if err := validateExportNode(node, m.limits); err != nil {
		return err
	}
	if value, known := nodeInputDType(&node, m); known {
		if err := ValidateOperator(node.OpType, opset, value); err != nil {
			return err
		}
	}
	if len(m.Nodes) >= m.limits.MaxNodes {
		return resourceCountLimit("onnx_nodes", len(m.Nodes)+1, m.limits.MaxNodes)
	}
	node.GoTorchOp = mapping.GoTorchOp
	node.Status = StatusExperimental
	m.Nodes = append(m.Nodes, node.Clone())
	return nil
}
