// Package interop menyediakan negosiasi kapabilitas backend/operator ONNX
// untuk TASK_14 (P18). Negosiasi memisahkan tiga hal yang sering tertukar:
//
//   - operator terdaftar di parser matrix (dapat diurai),
//   - operator ada di registry eksekusi tertutup (onnx_registry.go), dan
//   - backend konkret benar-benar mendukung kernel untuk invokasi
//     representatif yang diturunkan dari bentuk/dtype deklarasi graf.
//
// Backend yang terdaftar tetapi tidak mendukung invokasi dilaporkan
// sebagai tidak mampu untuk operator tersebut; tidak ada anggapan bahwa
// registrasi sama dengan dapat dieksekusi. Kernel QDQ/QOperator berjalan
// di dalam executor (Go murni) dan tidak bergantung pada backend compute.
package interop

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/tensor"
)

// ONNXBackendCapability adalah hasil negosiasi untuk satu backend.
type ONNXBackendCapability struct {
	BackendName    string            `json:"backend_name"`
	BackendKind    string            `json:"backend_kind"`
	ExecutableOps  []string          `json:"executable_ops"`
	MissingOps     []string          `json:"missing_ops"`
	MissingReasons map[string]string `json:"missing_reasons,omitempty"`
	FullyCapable   bool              `json:"fully_capable"`
}

// ONNXCapabilityNegotiation adalah hasil negosiasi model terhadap satu
// himpunan backend kandidat. Recommended adalah nama backend pertama (dalam
// urutan input) yang mampu menjalankan seluruh operator graf, atau kosong.
type ONNXCapabilityNegotiation struct {
	Domain      string                  `json:"domain"`
	Opset       int64                   `json:"opset"`
	Operators   []string                `json:"operators"`
	Backends    []ONNXBackendCapability `json:"backends"`
	Recommended string                  `json:"recommended,omitempty"`
}

func backendKindName(kind compute.BackendKind) string {
	switch kind {
	case compute.BackendReference:
		return "reference"
	case compute.BackendSIMD:
		return "simd"
	case compute.BackendBLAS:
		return "blas"
	default:
		return fmt.Sprintf("kind(%d)", uint8(kind))
	}
}

// graphOperators mengembalikan pasangan (domain, opType) unik dari graf
// dalam urutan kemunculan pertama.
func graphOperators(model *ONNXModel) []struct{ Domain, Op string } {
	seen := make(map[string]struct{})
	var out []struct{ Domain, Op string }
	for _, node := range model.Nodes {
		key := node.Domain + "\x00" + node.OpType
		if _, dup := seen[key]; dup {
			continue
		}
		seen[key] = struct{}{}
		out = append(out, struct{ Domain, Op string }{node.Domain, node.OpType})
	}
	return out
}

// syntheticComputeInvocation membangun KernelSpec dan Invocation
// representatif (metadata deklarasi graf, tanpa storage) untuk satu node
// berkernel compute. Alasan kekosongan dikembalikan sebagai string bila
// invokasi tidak dapat dibangun (bentuk/dtype tidak dinyatakan).
func syntheticComputeInvocation(model *ONNXModel, node *ONNXNode, entry ONNXExecutableOp, opset int64) (compute.KernelSpec, compute.Invocation, string) {
	_ = opset
	// Input komputasi: untuk reduksi hanya input data (posisi 0); selain
	// itu semua input non-kosong.
	var inputNames []string
	if entry.ShapeRule == ONNXShapeConv {
		// Kernel compute Conv hanya X dan W; bias ditambahkan executor.
		if len(node.Inputs) < 2 || node.Inputs[0] == "" || node.Inputs[1] == "" {
			return compute.KernelSpec{}, compute.Invocation{}, "conv inputs X and W are missing"
		}
		inputNames = []string{node.Inputs[0], node.Inputs[1]}
	} else if entry.ShapeRule == ONNXShapeReduceAxes || entry.ShapeRule == ONNXShapeReshape {
		if len(node.Inputs) == 0 || node.Inputs[0] == "" {
			return compute.KernelSpec{}, compute.Invocation{}, "reduce input is missing"
		}
		inputNames = []string{node.Inputs[0]}
	} else {
		for _, name := range node.Inputs {
			if name != "" {
				inputNames = append(inputNames, name)
			}
		}
	}
	if len(inputNames) == 0 {
		return compute.KernelSpec{}, compute.Invocation{}, "node has no inputs"
	}

	metas := make([]tensor.Metadata, len(inputNames))
	shapes := make([]shape.Shape, len(inputNames))
	var outDType dtype.DType
	for i, name := range inputNames {
		dt, knownType := model.ValueDType(name)
		dims, knownShape := model.ValueShape(name)
		if !knownType || !knownShape {
			return compute.KernelSpec{}, compute.Invocation{}, fmt.Sprintf("declared dtype/shape for input %q is unknown", name)
		}
		if !entry.SupportsInputDType(dt) {
			return compute.KernelSpec{}, compute.Invocation{}, fmt.Sprintf("input %q dtype %s is outside the registry subset", name, dt)
		}
		if i == 0 {
			outDType = dt
		} else if dt != outDType {
			return compute.KernelSpec{}, compute.Invocation{}, "compute inputs have mismatched dtypes"
		}
		shp, err := shape.New(dims...)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, fmt.Sprintf("declared shape for input %q is invalid: %v", name, err)
		}
		shapes[i] = shp
		meta, err := tensor.NewMetadata(dt, shp)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, fmt.Sprintf("metadata for input %q: %v", name, err)
		}
		metas[i] = meta
	}

	invocation := compute.Invocation{Inputs: make([]compute.Argument, len(metas))}
	for i, meta := range metas {
		invocation.Inputs[i] = compute.Argument{Metadata: meta}
	}

	spec := compute.KernelSpec{
		Operation: entry.ComputeOp,
		DType:     outDType,
		Layout:    tensor.LayoutContiguous,
	}

	switch entry.ShapeRule {
	case ONNXShapePreserve:
		outMeta := metas[0]
		invocation.Outputs = []compute.Argument{{Metadata: outMeta}}
		if entry.ComputeOp == compute.OpSoftmax {
			axis, err := normalizeSoftmaxAxisNode(node, len(shapes[0].Dims()))
			if err != nil {
				return compute.KernelSpec{}, compute.Invocation{}, err.Error()
			}
			spec.Axes = []int{axis}
		}
	case ONNXShapeTranspose:
		perm, err := resolveTransposePerm(node, len(shapes[0].Dims()))
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, err.Error()
		}
		inDims := shapes[0].Dims()
		outDims := make([]int64, len(inDims))
		for pos, ax := range perm {
			outDims[pos] = inDims[ax]
		}
		outShape, err := shape.New(outDims...)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, err.Error()
		}
		outMeta, err := tensor.NewMetadata(outDType, outShape)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, err.Error()
		}
		invocation.Outputs = []compute.Argument{{Metadata: outMeta}}
		spec.Axes = perm
	case ONNXShapeConcat:
		rank := len(shapes[0].Dims())
		axis, err := resolveConcatAxis(node, rank)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, err.Error()
		}
		outDims := append([]int64(nil), shapes[0].Dims()...)
		var sum int64
		for _, shp := range shapes {
			dims := shp.Dims()
			if len(dims) != rank {
				return compute.KernelSpec{}, compute.Invocation{}, "concat input ranks differ"
			}
			for d := range dims {
				if d != axis && dims[d] != outDims[d] {
					return compute.KernelSpec{}, compute.Invocation{}, "concat non-axis dimensions differ"
				}
			}
			sum, err = checkedArtifactAdd(sum, dims[axis])
			if err != nil {
				return compute.KernelSpec{}, compute.Invocation{}, err.Error()
			}
		}
		outDims[axis] = sum
		outShape, err := shape.New(outDims...)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, err.Error()
		}
		outMeta, err := tensor.NewMetadata(outDType, outShape)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, err.Error()
		}
		invocation.Outputs = []compute.Argument{{Metadata: outMeta}}
		spec.Axes = []int{axis}
	case ONNXShapeConv:
		params, err := resolveONNXConvParams(node)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, err.Error()
		}
		outDims, err := onnxConvOutputDims(shapes[0].Dims(), shapes[1].Dims(), params)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, err.Error()
		}
		outShape, err := shape.New(outDims...)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, err.Error()
		}
		outMeta, err := tensor.NewMetadata(outDType, outShape)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, err.Error()
		}
		invocation.Outputs = []compute.Argument{{Metadata: outMeta}}
		spec.Stride = []int{int(params.stride[0]), int(params.stride[1])}
		spec.Padding = []int{int(params.padding[0]), int(params.padding[1])}
		spec.Dilation = []int{int(params.dilation[0]), int(params.dilation[1])}
		spec.Groups = int(params.group)
	case ONNXShapeReshape:
		shapeValues, reason := negotiationReshapeShape(model, node)
		if reason != "" {
			return compute.KernelSpec{}, compute.Invocation{}, reason
		}
		outDims, err := onnxReshapeDims(shapes[0].Dims(), shapeValues)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, err.Error()
		}
		outShape, err := shape.New(outDims...)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, err.Error()
		}
		outMeta, err := tensor.NewMetadata(outDType, outShape)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, err.Error()
		}
		invocation.Outputs = []compute.Argument{{Metadata: outMeta}}
	case ONNXShapeBroadcast:
		outShape, err := tensor.BroadcastShapes(shapes...)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, fmt.Sprintf("broadcast shapes incompatible: %v", err)
		}
		outMeta, err := tensor.NewMetadata(outDType, outShape)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, err.Error()
		}
		invocation.Outputs = []compute.Argument{{Metadata: outMeta}}
	case ONNXShapeMatMulRank2, ONNXShapeMatMul:
		if len(inputNames) < 2 {
			return compute.KernelSpec{}, compute.Invocation{}, "MatMul requires 2 inputs"
		}
		aDims := shapes[0].Dims()
		bDims := shapes[1].Dims()
		if entry.ShapeRule == ONNXShapeMatMulRank2 && (len(aDims) != 2 || len(bDims) != 2) {
			return compute.KernelSpec{}, compute.Invocation{}, "MatMul declared shapes are not rank-2 compatible"
		}
		outDims, err := matMulBroadcastDims(aDims, bDims)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, err.Error()
		}
		outShape, err := shape.New(outDims...)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, err.Error()
		}
		outMeta, err := tensor.NewMetadata(outDType, outShape)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, err.Error()
		}
		invocation.Outputs = []compute.Argument{{Metadata: outMeta}}
	case ONNXShapeReduceAxes:
		axes, keepDims, reason := negotiationReduceAxes(model, node)
		if reason != "" {
			return compute.KernelSpec{}, compute.Invocation{}, reason
		}
		dims := shapes[0].Dims()
		normalized, err := normalizeReduceAxes(axes, len(dims), node.OpType)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, err.Error()
		}
		if len(normalized) == 0 {
			normalized = make([]int, len(dims))
			for i := range normalized {
				normalized[i] = i
			}
		}
		axisSet := make(map[int]struct{}, len(normalized))
		for _, ax := range normalized {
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
			return compute.KernelSpec{}, compute.Invocation{}, err.Error()
		}
		outMeta, err := tensor.NewMetadata(outDType, outShape)
		if err != nil {
			return compute.KernelSpec{}, compute.Invocation{}, err.Error()
		}
		invocation.Outputs = []compute.Argument{{Metadata: outMeta}}
		spec.Axes = normalized
		spec.KeepDims = keepDims
	default:
		return compute.KernelSpec{}, compute.Invocation{}, fmt.Sprintf("shape rule %s is not a compute-kernel rule", entry.ShapeRule)
	}
	return spec, invocation, ""
}

// negotiationReduceAxes menyelesaikan sumbu reduksi dari initializer
// konstan atau atribut, meniru jalur executor.
func negotiationReduceAxes(model *ONNXModel, node *ONNXNode) ([]int64, bool, string) {
	keepDims := attributeInt(node, "keepdims") != 0
	if len(node.Inputs) >= 2 && node.Inputs[1] != "" {
		// Pembacaan map initializers di bawah read-lock (D1-1).
		model.mu.RLock()
		init, ok := model.initializers[node.Inputs[1]]
		model.mu.RUnlock()
		if ok && init != nil {
			meta, err := init.Metadata()
			if err != nil {
				return nil, false, err.Error()
			}
			if meta.DType() != dtype.Int64 {
				return nil, false, "reduce axes input must be int64"
			}
			values, err := tensor.Read[int64](init)
			if err != nil {
				return nil, false, err.Error()
			}
			return values, keepDims, ""
		}
	}
	if attr, ok := node.Attributes["axes"]; ok && attr.Kind == ONNXAttributeInts {
		return append([]int64(nil), attr.Ints...), keepDims, ""
	}
	if attr, ok := node.Attributes["axes"]; ok && attr.Kind == ONNXAttributeInt {
		return []int64{attr.Int}, keepDims, ""
	}
	return nil, keepDims, ""
}

// negotiationReshapeShape membaca tensor shape Reshape dari initializer
// konstan model, meniru jalur executor. Mengembalikan string alasan bila
// nilai shape tidak dapat diselesaikan pada negosiasi.
func negotiationReshapeShape(model *ONNXModel, node *ONNXNode) ([]int64, string) {
	if len(node.Inputs) < 2 || node.Inputs[1] == "" {
		return nil, "reshape shape input is missing"
	}
	model.mu.RLock()
	init, ok := model.initializers[node.Inputs[1]]
	model.mu.RUnlock()
	if !ok || init == nil {
		return nil, "reshape shape input is not a constant initializer"
	}
	meta, err := init.Metadata()
	if err != nil {
		return nil, err.Error()
	}
	if meta.DType() != dtype.Int64 {
		return nil, "reshape shape input must be int64"
	}
	values, err := tensor.Read[int64](init)
	if err != nil {
		return nil, err.Error()
	}
	return values, ""
}

// capabilityMaxSyntheticElements membatasi jumlah elemen tensor sintetis
// yang benar-benar dialokasikan selama negosiasi. Bentuk yang lebih besar
// tetap dinegosiasikan dalam mode metadata-saja (Supports langsung), tetapi
// Explain registry yang memvalidasi storage akan melaporkan tidak mampu.
const capabilityMaxSyntheticElements int64 = 1 << 20

// materializeSyntheticInvocation mengganti storage nil pada invocation
// sintetis dengan storage tensor nyata berukuran kecil agar validasi
// Argument (mis. Registry.Explain) dapat berjalan. Mengembalikan fungsi
// cleanup yang harus dipanggil pemanggil setelah negosiasi selesai.
func materializeSyntheticInvocation(invocation compute.Invocation) (compute.Invocation, func(), string) {
	var allocated []*tensor.Tensor
	cleanup := func() {
		for _, t := range allocated {
			_ = t.Close()
		}
	}
	attach := func(arg compute.Argument) (compute.Argument, string) {
		numel, err := arg.Metadata.Shape().Numel()
		if err != nil || numel > capabilityMaxSyntheticElements {
			return arg, ""
		}
		t, err := tensor.NewTensor(arg.Metadata.DType(), arg.Metadata.Shape().Dims()...)
		if err != nil {
			return arg, fmt.Sprintf("allocate synthetic tensor: %v", err)
		}
		storage, offset, err := t.Storage()
		if err != nil {
			_ = t.Close()
			return arg, fmt.Sprintf("synthetic tensor storage: %v", err)
		}
		allocated = append(allocated, t)
		arg.Storage = storage
		arg.Offset = offset
		return arg, ""
	}
	out := compute.Invocation{
		Inputs:  make([]compute.Argument, len(invocation.Inputs)),
		Outputs: make([]compute.Argument, len(invocation.Outputs)),
	}
	for i, arg := range invocation.Inputs {
		attached, reason := attach(arg)
		if reason != "" {
			cleanup()
			return compute.Invocation{}, func() {}, reason
		}
		out.Inputs[i] = attached
	}
	for i, arg := range invocation.Outputs {
		attached, reason := attach(arg)
		if reason != "" {
			cleanup()
			return compute.Invocation{}, func() {}, reason
		}
		out.Outputs[i] = attached
	}
	return out, cleanup, ""
}

// backendSupports memanggil Supports dengan pemulihan panic agar backend
// yang tidak patuh tidak dapat menjatuhkan proses negosiasi.
func backendSupports(backend compute.Backend, spec compute.KernelSpec, invocation compute.Invocation) (supported bool, reason string) {
	defer func() {
		if recovered := recover(); recovered != nil {
			supported = false
			reason = fmt.Sprintf("backend Supports panicked: %v", recovered)
		}
	}()
	if backend.Supports(spec, invocation) {
		return true, ""
	}
	return false, "backend does not support the requested kernel spec"
}

func negotiationBase(model *ONNXModel) (string, int64, []struct{ Domain, Op string }, error) {
	if model == nil {
		return "", 0, nil, fmt.Errorf("%w: nil ONNX model", errs.ErrInvalidArgument)
	}
	opset, ok := model.Opset(onnxDefaultDomain)
	if !ok {
		return "", 0, nil, fmt.Errorf("%w: ONNX graph has no default-domain opset import", errs.ErrInvalidSerialization)
	}
	ops := graphOperators(model)
	return onnxDefaultDomain, opset, ops, nil
}

func opNames(ops []struct{ Domain, Op string }) []string {
	names := make([]string, 0, len(ops))
	seen := make(map[string]struct{})
	for _, op := range ops {
		if _, dup := seen[op.Op]; dup {
			continue
		}
		seen[op.Op] = struct{}{}
		names = append(names, op.Op)
	}
	return names
}
