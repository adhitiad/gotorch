package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/tensor"
)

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

// matMulBroadcastDims menghitung bentuk output matmul rank>=2 dengan
// broadcast dimensi batch ala ONNX/NumPy: [batch..., M, K] x [batch..., K, N]
// -> [batch..., M, N]. Dimensi batch yang hilang diartikan 1.
func matMulBroadcastDims(aDims, bDims []int64) ([]int64, error) {
	if len(aDims) < 2 || len(bDims) < 2 {
		return nil, fmt.Errorf("%w: MatMul hanya mendukung input rank>=2", errs.ErrInvalidArgument)
	}
	if aDims[len(aDims)-1] != bDims[len(bDims)-2] {
		return nil, fmt.Errorf("%w: MatMul dimensi tidak cocok: %d vs %d", errs.ErrInvalidArgument, aDims[len(aDims)-1], bDims[len(bDims)-2])
	}
	aBatch, err := shape.New(aDims[:len(aDims)-2]...)
	if err != nil {
		return nil, err
	}
	bBatch, err := shape.New(bDims[:len(bDims)-2]...)
	if err != nil {
		return nil, err
	}
	batch, err := tensor.BroadcastShapes(aBatch, bBatch)
	if err != nil {
		return nil, err
	}
	outDims := append([]int64(nil), batch.Dims()...)
	outDims = append(outDims, aDims[len(aDims)-2], bDims[len(bDims)-1])
	return outDims, nil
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
	case ONNXShapeMatMul:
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
		outDims, err := matMulBroadcastDims(aMeta.Shape().Dims(), bMeta.Shape().Dims())
		if err != nil {
			return shape.Shape{}, err
		}
		return shape.New(outDims...)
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
// checkOutputElements menegakkan batas elemen output executor pada
// bentuk hasil inferensi runtime (bug-hunt C1).
func (e *ONNXExecutor) checkOutputElements(dims []int64) error {
	if _, overflow := checkedTensorElements(dims, e.limits.MaxElements); overflow {
		return &ResourceLimitError{Limit: "onnx_output_elements", Actual: -1, Allowed: e.limits.MaxElements}
	}
	return nil
}

func (e *ONNXExecutor) allocateNamedOutput(name string, dt dtype.DType, dims []int64) (*tensor.Tensor, error) {
	if err := e.checkOutputElements(dims); err != nil {
		return nil, err
	}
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

// resolveTransposePerm menyelesaikan atribut perm Transpose: dari atribut
// ints bila ada, selain itu pembalikan urutan sumbu (default ONNX).
// Permutasi divalidasi terhadap rank input.
func resolveTransposePerm(node *ONNXNode, rank int) ([]int, error) {
	var perm []int64
	if attr, ok := node.Attributes["perm"]; ok {
		if attr.Kind != ONNXAttributeInts {
			return nil, fmt.Errorf("%w: operator %q atribut perm harus ints", errs.ErrInvalidArgument, node.OpType)
		}
		perm = attr.Ints
	} else {
		perm = make([]int64, rank)
		for i := range perm {
			perm[i] = int64(rank - 1 - i)
		}
	}
	if len(perm) != rank {
		return nil, fmt.Errorf("%w: operator %q permutasi %v tidak cocok dengan rank %d", errs.ErrInvalidArgument, node.OpType, perm, rank)
	}
	normalized := make([]int, rank)
	seen := make(map[int]struct{}, rank)
	for i, ax := range perm {
		idx := ax
		if idx < 0 {
			idx += int64(rank)
		}
		if idx < 0 || idx >= int64(rank) {
			return nil, fmt.Errorf("%w: operator %q sumbu perm %d di luar rank %d", errs.ErrInvalidArgument, node.OpType, ax, rank)
		}
		if _, dup := seen[int(idx)]; dup {
			return nil, fmt.Errorf("%w: operator %q sumbu perm %d duplikat", errs.ErrInvalidArgument, node.OpType, ax)
		}
		seen[int(idx)] = struct{}{}
		normalized[i] = int(idx)
	}
	return normalized, nil
}

// onnxReshapeDims menghitung bentuk output Reshape dari nilai tensor shape
// dengan semantik allowzero=false ONNX: entri 0 menyalin dimensi input pada
// indeks yang sama, tepat satu entri -1 disimpulkan dari jumlah elemen, dan
// jumlah elemen harus cocok. Dipakai bersama jalur executor dan negosiasi.
func onnxReshapeDims(inDims, shapeValues []int64) ([]int64, error) {
	inNumel := int64(1)
	for _, d := range inDims {
		if d < 0 {
			return nil, fmt.Errorf("%w: Reshape input dimensions must be static", errs.ErrInvalidArgument)
		}
		if d > 0 && inNumel > maxSafetensorsInt64/d {
			return nil, fmt.Errorf("%w: Reshape input element count overflows", errs.ErrShapeOverflow)
		}
		inNumel *= d
	}
	outDims := make([]int64, len(shapeValues))
	inferred := -1
	knownNumel := int64(1)
	for i, v := range shapeValues {
		switch {
		case v == -1:
			if inferred >= 0 {
				return nil, fmt.Errorf("%w: Reshape shape %v has more than one inferred dimension", errs.ErrInvalidArgument, shapeValues)
			}
			inferred = i
			outDims[i] = -1
		case v == 0:
			if i >= len(inDims) {
				return nil, fmt.Errorf("%w: Reshape shape entry 0 at position %d exceeds input rank %d", errs.ErrInvalidArgument, i, len(inDims))
			}
			outDims[i] = inDims[i]
			if outDims[i] > 0 && knownNumel > maxSafetensorsInt64/outDims[i] {
				return nil, fmt.Errorf("%w: Reshape output element count overflows", errs.ErrShapeOverflow)
			}
			knownNumel *= outDims[i]
		case v < -1:
			return nil, fmt.Errorf("%w: Reshape shape entry %d is invalid", errs.ErrInvalidArgument, v)
		default:
			outDims[i] = v
			if knownNumel > maxSafetensorsInt64/v {
				return nil, fmt.Errorf("%w: Reshape output element count overflows", errs.ErrShapeOverflow)
			}
			knownNumel *= v
		}
	}
	if inferred >= 0 {
		if knownNumel == 0 || inNumel%knownNumel != 0 {
			return nil, fmt.Errorf("%w: Reshape cannot infer dimension for shape %v from %d elements", errs.ErrInvalidArgument, shapeValues, inNumel)
		}
		outDims[inferred] = inNumel / knownNumel
	} else if knownNumel != inNumel {
		return nil, fmt.Errorf("%w: Reshape shape %v has %d elements, input has %d", errs.ErrInvalidArgument, shapeValues, knownNumel, inNumel)
	}
	return outDims, nil
}

// normalizeSoftmaxAxisNode menyelesaikan atribut axis Softmax/LogSoftmax
// (default -1) terhadap rank. Rank-0 hanya menerima axis 0/-1 dan
// mengembalikan 0.
func normalizeSoftmaxAxisNode(node *ONNXNode, rank int) (int, error) {
	axis := attributeInt(node, "axis")
	// attributeInt mengembalikan 0 untuk atribut absen; bedakan keberadaan.
	if _, present := node.Attributes["axis"]; !present {
		axis = -1
	}
	if rank == 0 {
		if axis == 0 || axis == -1 {
			return 0, nil
		}
		return 0, fmt.Errorf("%w: operator %q sumbu %d di luar rank 0", errs.ErrInvalidArgument, node.OpType, axis)
	}
	idx := axis
	if idx < 0 {
		idx += int64(rank)
	}
	if idx < 0 || idx >= int64(rank) {
		return 0, fmt.Errorf("%w: operator %q sumbu %d di luar rank %d", errs.ErrInvalidArgument, node.OpType, axis, rank)
	}
	return int(idx), nil
}

// attributeFloatValue membaca atribut float node (atau int sebagai numerik)
// dengan nilai default bila absen.
func attributeFloatValue(node *ONNXNode, name string, fallback float64) float64 {
	attr, ok := node.Attributes[name]
	if !ok {
		return fallback
	}
	if attr.Kind == ONNXAttributeFloat {
		return float64(attr.Float)
	}
	if attr.Kind == ONNXAttributeInt {
		return float64(attr.Int)
	}
	return fallback
}
