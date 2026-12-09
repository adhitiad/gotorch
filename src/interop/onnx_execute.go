// Package interop menyediakan eksekusi graf ONNX terkuantisasi untuk TASK_14
// (P18). File ini mengimplementasikan T14.5: pemisahan parser ONNX dari
// executable graph loader, executor node-by-node yang digerakkan oleh
// registry operator tertutup (onnx_registry.go), dan jalur QDQ
// (QuantizeLinear/DequantizeLinear) dengan validasi skala, titik nol, sumbu,
// signedness, pembulatan, dan saturasi.
//
// Eksekusi dilakukan oleh Go murni melalui paket compute; tidak ada runtime
// ONNX eksternal, Python, CGo, atau Rust yang dipanggil.
package interop

import (
	"context"
	"errors"
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/tensor"
)

// ONNXExecutor mengeksekusi graf ONNX yang sudah diurai dan divalidasi.
// Nilai intermediate disimpan dalam toko nilai yang diindeks nama.
type ONNXExecutor struct {
	mu      sync.Mutex
	model   *ONNXModel
	backend compute.Backend
	values  map[string]*tensor.Tensor
	limits  ONNXLimits
}

// NewONNXExecutor membuat executor untuk model ONNX yang diberikan.
// Bentuk dinamis yang dideklarasikan (dimensi negatif pada input/output
// yang diketahui) ditolak secara eksplisit: executor hanya menjalankan
// graf statis yang bentuknya dapat diverifikasi dari tensor konkret.
func NewONNXExecutor(model *ONNXModel, backend compute.Backend) (*ONNXExecutor, error) {
	if model == nil {
		return nil, fmt.Errorf("%w: nil ONNX model", errs.ErrInvalidArgument)
	}
	if backend == nil {
		return nil, fmt.Errorf("%w: nil compute backend", errs.ErrInvalidArgument)
	}
	for _, info := range model.Inputs {
		if err := validateStaticDeclaredShape(info); err != nil {
			return nil, err
		}
	}
	for _, info := range model.Outputs {
		if err := validateStaticDeclaredShape(info); err != nil {
			return nil, err
		}
	}
	return &ONNXExecutor{
		model:   model,
		backend: backend,
		values:  make(map[string]*tensor.Tensor),
		limits:  model.limits,
	}, nil
}

// validateStaticDeclaredShape menolak dimensi dinamis (negatif) pada
// deklarasi bentuk yang diketahui.
func validateStaticDeclaredShape(info ONNXValueInfo) error {
	if !info.ShapeKnown {
		return nil
	}
	for _, dim := range info.Shape {
		if dim < 0 {
			return fmt.Errorf("%w: ONNX %q has dynamic dimension %d; dynamic shapes are not executable", errs.ErrUnsupportedOperation, info.Name, dim)
		}
	}
	return nil
}

// Run mengeksekusi graf dengan tensor input yang diberikan dan mengembalikan
// tensor output. Pemanggil bertanggung jawab menutup tensor output yang
// dikembalikan.
func (e *ONNXExecutor) Run(ctx context.Context, inputs map[string]*tensor.Tensor) (map[string]*tensor.Tensor, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if inputs == nil {
		inputs = make(map[string]*tensor.Tensor)
	}

	// Inisialisasi nilai dengan input graf.
	for _, input := range e.model.Inputs {
		t, ok := inputs[input.Name]
		if !ok {
			return nil, fmt.Errorf("%w: input graf %q tidak disediakan", errs.ErrInvalidArgument, input.Name)
		}
		if _, err := t.Retain(); err != nil {
			return nil, fmt.Errorf("retain input %q: %w", input.Name, err)
		}
		e.values[input.Name] = t
	}

	// Inisialisasi nilai dengan initializer (bobot konstan).
	for name, init := range e.model.initializers {
		if _, exists := e.values[name]; !exists {
			if _, err := init.Retain(); err != nil {
				return nil, fmt.Errorf("retain initializer %q: %w", name, err)
			}
			e.values[name] = init
		}
	}

	// Eksekusi node dalam urutan graf (node ONNX sudah dalam urutan topologis).
	for _, node := range e.model.Nodes {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if err := e.executeNode(ctx, &node); err != nil {
			return nil, fmt.Errorf("node %q (op %q): %w", node.Name, node.OpType, err)
		}
	}

	// Kumpulkan output graf.
	outputs := make(map[string]*tensor.Tensor, len(e.model.Outputs))
	for _, output := range e.model.Outputs {
		t, ok := e.values[output.Name]
		if !ok {
			return nil, fmt.Errorf("%w: output graf %q tidak dihasilkan oleh graf", errs.ErrInternal, output.Name)
		}
		outputs[output.Name] = t
	}
	return outputs, nil
}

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
	if err := compute.Run(ctx, e.backend, spec, invocation); err != nil {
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
	if err := compute.Run(ctx, e.backend, spec, invocation); err != nil {
		_ = out.Close()
		return fmt.Errorf("eksekusi compute %s: %w", entry.ComputeOp, err)
	}
	e.values[node.Outputs[0]] = out
	return nil
}

func allAxes(rank int) []int64 {
	axes := make([]int64, rank)
	for i := range axes {
		axes[i] = int64(i)
	}
	return axes
}

func normalizeReduceAxes(axes []int64, rank int, op string) ([]int, error) {
	normalized := make([]int, 0, len(axes))
	seen := make(map[int]struct{}, len(axes))
	for _, ax := range axes {
		idx := ax
		if idx < 0 {
			idx += int64(rank)
		}
		if idx < 0 || idx >= int64(rank) {
			return nil, fmt.Errorf("%w: operator %q sumbu %d di luar rentang rank %d", errs.ErrInvalidArgument, op, ax, rank)
		}
		if _, duplicate := seen[int(idx)]; duplicate {
			return nil, fmt.Errorf("%w: operator %q sumbu %d duplikat", errs.ErrInvalidArgument, op, ax)
		}
		seen[int(idx)] = struct{}{}
		normalized = append(normalized, int(idx))
	}
	return normalized, nil
}

func (e *ONNXExecutor) resolveReduceAxes(node *ONNXNode, alignedInputs []*tensor.Tensor) ([]int64, bool, error) {
	keepDims := attributeInt(node, "keepdims") != 0
	// Sumbu dari input konstan int64 (posisi 1) bila tersedia.
	if len(alignedInputs) >= 2 && alignedInputs[1] != nil {
		meta, err := alignedInputs[1].Metadata()
		if err != nil {
			return nil, false, err
		}
		if meta.DType() != dtype.Int64 {
			return nil, false, fmt.Errorf("%w: operator %q input axes harus int64, dapat %s", errs.ErrUnsupportedDType, node.OpType, meta.DType())
		}
		values, err := tensor.Read[int64](alignedInputs[1])
		if err != nil {
			return nil, false, err
		}
		return values, keepDims, nil
	}
	// Sumbu dari atribut untuk opset >= 18, atau default semua sumbu.
	if attr, ok := node.Attributes["axes"]; ok && attr.Kind == ONNXAttributeInts {
		return append([]int64(nil), attr.Ints...), keepDims, nil
	}
	if attr, ok := node.Attributes["axes"]; ok && attr.Kind == ONNXAttributeInt {
		return []int64{attr.Int}, keepDims, nil
	}
	// Tanpa sumbu eksplisit (atau sumbu kosong): seluruh dimensi direduksi,
	// sesuai semantik opset 11-17 tanpa input axes. Pemanggil
	// executeReduceNode menerjemahkan axes kosong menjadi semua sumbu.
	return nil, keepDims, nil
}

func validateComputeInputDTypes(node *ONNXNode, inputs []*tensor.Tensor, entry ONNXExecutableOp) (dtype.DType, error) {
	var outputDType dtype.DType
	for i, t := range inputs {
		meta, err := t.Metadata()
		if err != nil {
			return dtype.Invalid, err
		}
		dt := meta.DType()
		if !entry.SupportsInputDType(dt) {
			return dtype.Invalid, fmt.Errorf("%w: operator %q tidak mendukung dtype input %s", errs.ErrUnsupportedDType, node.OpType, dt)
		}
		if i == 0 {
			outputDType = dt
			continue
		}
		if dt != outputDType {
			return dtype.Invalid, fmt.Errorf("%w: operator %q membutuhkan dtype input yang sama, dapat %s dan %s", errs.ErrInvalidArgument, node.OpType, outputDType, dt)
		}
	}
	return outputDType, nil
}

func buildComputeInvocation(inputs, outputs []*tensor.Tensor) (compute.Invocation, func(), error) {
	invocation := compute.Invocation{
		Inputs:  make([]compute.Argument, len(inputs)),
		Outputs: make([]compute.Argument, len(outputs)),
	}
	for i, t := range inputs {
		meta, err := t.Metadata()
		if err != nil {
			return compute.Invocation{}, func() {}, err
		}
		storage, offset, err := t.Storage()
		if err != nil {
			return compute.Invocation{}, func() {}, err
		}
		invocation.Inputs[i] = compute.Argument{Metadata: meta, Storage: storage, Offset: offset}
	}
	for i, t := range outputs {
		meta, err := t.Metadata()
		if err != nil {
			return compute.Invocation{}, func() {}, err
		}
		storage, offset, err := t.Storage()
		if err != nil {
			return compute.Invocation{}, func() {}, err
		}
		invocation.Outputs[i] = compute.Argument{Metadata: meta, Storage: storage, Offset: offset}
	}
	return invocation, func() {}, nil
}

func (e *ONNXExecutor) inferOutputShape(node *ONNXNode, inputs []*tensor.Tensor, entry ONNXExecutableOp) (shape.Shape, error) {
	if len(inputs) == 0 {
		return shape.Shape{}, fmt.Errorf("%w: node %q tidak memiliki input", errs.ErrInvalidArgument, node.OpType)
	}
	switch entry.ShapeRule {
	case ONNXShapePreserve:
		meta, err := inputs[0].Metadata()
		if err != nil {
			return shape.Shape{}, err
		}
		return meta.Shape(), nil
	case ONNXShapeMatMulRank2:
		if len(inputs) < 2 {
			return shape.Shape{}, fmt.Errorf("%w: MatMul membutuhkan 2 input", errs.ErrInvalidArgument)
		}
		aMeta, err := inputs[0].Metadata()
		if err != nil {
			return shape.Shape{}, err
		}
		bMeta, err := inputs[1].Metadata()
		if err != nil {
			return shape.Shape{}, err
		}
		aDims := aMeta.Shape().Dims()
		bDims := bMeta.Shape().Dims()
		if len(aDims) != 2 || len(bDims) != 2 {
			return shape.Shape{}, fmt.Errorf("%w: MatMul hanya mendukung input rank-2", errs.ErrInvalidArgument)
		}
		if aDims[1] != bDims[0] {
			return shape.Shape{}, fmt.Errorf("%w: MatMul dimensi tidak cocok: %d vs %d", errs.ErrInvalidArgument, aDims[1], bDims[0])
		}
		return shape.New(aDims[0], bDims[1])
	case ONNXShapeBroadcast:
		inputShapes := make([]shape.Shape, len(inputs))
		for i, t := range inputs {
			meta, err := t.Metadata()
			if err != nil {
				return shape.Shape{}, err
			}
			inputShapes[i] = meta.Shape()
		}
		return tensor.BroadcastShapes(inputShapes...)
	default:
		return shape.Shape{}, fmt.Errorf("%w: operator %q aturan bentuk %s tidak ditangani oleh jalur compute generik", errs.ErrUnsupportedOperation, node.OpType, entry.ShapeRule)
	}
}

// allocateNamedOutput membuat atau mengambil tensor output dengan nama yang
// diberikan. Digunakan oleh operasi QDQ/QOperator yang perlu menuliskan ke
// tensor yang sudah ada.
func (e *ONNXExecutor) allocateNamedOutput(name string, dt dtype.DType, dims []int64) (*tensor.Tensor, error) {
	if existing, ok := e.values[name]; ok {
		meta, err := existing.Metadata()
		if err != nil {
			return nil, err
		}
		existingDims := meta.Shape().Dims()
		if len(existingDims) != len(dims) {
			return nil, fmt.Errorf("%w: output %q sudah ada dengan peringkat %d, ingin %d", errs.ErrInvalidArgument, name, len(existingDims), len(dims))
		}
		for i := range existingDims {
			if existingDims[i] != dims[i] {
				return nil, fmt.Errorf("%w: output %q sudah ada dengan dimensi %v, ingin %v", errs.ErrInvalidArgument, name, existingDims, dims)
			}
		}
		if meta.DType() != dt {
			return nil, fmt.Errorf("%w: output %q sudah ada dengan dtype %s, ingin %s", errs.ErrInvalidArgument, name, meta.DType(), dt)
		}
		return existing, nil
	}
	return tensor.NewTensor(dt, dims...)
}

// Close melepaskan semua nilai intermediate yang dimiliki executor. Input dan
// initializer yang dipinjam dari pemanggil ditutup kembali melalui Retain yang
// dilakukan saat NewONNXExecutor, sehingga pemanggil tetap bertanggung jawab
// menutup salinan asli mereka.
func (e *ONNXExecutor) Close() error {
	e.mu.Lock()
	values := e.values
	e.values = make(map[string]*tensor.Tensor)
	e.mu.Unlock()

	var closeErr error
	for name, t := range values {
		if err := t.Close(); err != nil {
			closeErr = errors.Join(closeErr, fmt.Errorf("close value %q: %w", name, err))
		}
	}
	return closeErr
}
