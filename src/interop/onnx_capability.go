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
	"sort"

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
	if entry.ShapeRule == ONNXShapeReduceAxes {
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
		if init, ok := model.initializers[node.Inputs[1]]; ok && init != nil {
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

// NegotiateONNXCapabilities menegosiasikan setiap operator graf terhadap
// backend kandidat yang diberikan (dalam urutan input). Backend hanya
// dinyatakan mampu untuk operator berkernel compute bila Supports-nya
// menerima invokasi representatif graf; kernel QDQ/QOperator executor
// dinyatakan dapat dieksekusi pada setiap backend karena berjalan di
// dalam executor, bukan di backend.
func NegotiateONNXCapabilities(model *ONNXModel, backends []compute.Backend) (ONNXCapabilityNegotiation, error) {
	if len(backends) == 0 {
		return ONNXCapabilityNegotiation{}, fmt.Errorf("%w: at least one backend is required", errs.ErrInvalidArgument)
	}
	domain, opset, ops, err := negotiationBase(model)
	if err != nil {
		return ONNXCapabilityNegotiation{}, err
	}
	result := ONNXCapabilityNegotiation{Domain: domain, Opset: opset, Operators: opNames(ops)}

	// Precompute invokasi sintetis per operator unik (domain, op).
	type opPlan struct {
		entry ONNXExecutableOp
		found bool
		spec  compute.KernelSpec
		inv   compute.Invocation
		miss  string
	}
	plans := make(map[string]opPlan, len(ops))
	var cleanups []func()
	defer func() {
		for _, cleanup := range cleanups {
			cleanup()
		}
	}()
	for _, op := range ops {
		key := op.Domain + "\x00" + op.Op
		entry, found := LookupExecutableOperator(op.Domain, op.Op, opset)
		plan := opPlan{entry: entry, found: found}
		if !found {
			if op.Domain != onnxDefaultDomain {
				plan.miss = fmt.Sprintf("domain %q is not executable (closed registry is default-domain only)", op.Domain)
			} else {
				plan.miss = "operator is not in the closed executable registry"
			}
		} else if entry.KernelKind == ONNXKernelCompute {
			node := findNodeByOp(model, op.Domain, op.Op)
			spec, inv, reason := syntheticComputeInvocation(model, node, entry, opset)
			if reason == "" {
				materialized, cleanup, matReason := materializeSyntheticInvocation(inv)
				if matReason != "" {
					reason = matReason
				} else {
					inv = materialized
					cleanups = append(cleanups, cleanup)
				}
			}
			plan.spec = spec
			plan.inv = inv
			plan.miss = reason
		}
		plans[key] = plan
	}

	for _, backend := range backends {
		if backend == nil {
			return ONNXCapabilityNegotiation{}, fmt.Errorf("%w: nil backend in negotiation", errs.ErrInvalidArgument)
		}
		capability := ONNXBackendCapability{
			BackendName:    backend.Name(),
			BackendKind:    backendKindName(backend.Kind()),
			MissingReasons: make(map[string]string),
		}
		for _, op := range ops {
			plan := plans[op.Domain+"\x00"+op.Op]
			switch {
			case !plan.found:
				capability.MissingOps = append(capability.MissingOps, op.Op)
				capability.MissingReasons[op.Op] = plan.miss
			case plan.entry.KernelKind != ONNXKernelCompute:
				capability.ExecutableOps = append(capability.ExecutableOps, op.Op)
			case plan.miss != "":
				capability.MissingOps = append(capability.MissingOps, op.Op)
				capability.MissingReasons[op.Op] = plan.miss
			default:
				if supported, reason := backendSupports(backend, plan.spec, plan.inv); supported {
					capability.ExecutableOps = append(capability.ExecutableOps, op.Op)
				} else {
					capability.MissingOps = append(capability.MissingOps, op.Op)
					capability.MissingReasons[op.Op] = reason
				}
			}
		}
		capability.FullyCapable = len(capability.MissingOps) == 0
		if capability.FullyCapable && result.Recommended == "" {
			result.Recommended = capability.BackendName
		}
		result.Backends = append(result.Backends, capability)
	}
	return result, nil
}

// findNodeByOp mengembalikan node pertama dengan domain/op yang cocok.
func findNodeByOp(model *ONNXModel, domain, op string) *ONNXNode {
	for i := range model.Nodes {
		if model.Nodes[i].Domain == domain && model.Nodes[i].OpType == op {
			return &model.Nodes[i]
		}
	}
	return &ONNXNode{Domain: domain, OpType: op}
}

// NegotiateONNXCapabilitiesWithRegistry menegosiasikan graf terhadap semua
// backend dalam compute.Registry menggunakan Explain (tanpa eksekusi).
// Atribusi per backend berasal dari kandidat keputusan dispatch.
func NegotiateONNXCapabilitiesWithRegistry(registry *compute.Registry, model *ONNXModel) (ONNXCapabilityNegotiation, error) {
	if registry == nil {
		return ONNXCapabilityNegotiation{}, fmt.Errorf("%w: nil compute registry", errs.ErrInvalidArgument)
	}
	names := registry.Backends()
	if len(names) == 0 {
		return ONNXCapabilityNegotiation{}, fmt.Errorf("%w: compute registry has no backends (empty or closed)", errs.ErrInvalidState)
	}
	domain, opset, ops, err := negotiationBase(model)
	if err != nil {
		return ONNXCapabilityNegotiation{}, err
	}
	result := ONNXCapabilityNegotiation{Domain: domain, Opset: opset, Operators: opNames(ops)}
	indexByName := make(map[string]int, len(names))
	for _, name := range names {
		indexByName[name] = len(result.Backends)
		result.Backends = append(result.Backends, ONNXBackendCapability{
			BackendName:    name,
			MissingReasons: make(map[string]string),
		})
	}
	markMissing := func(opName, reason string) {
		for i := range result.Backends {
			result.Backends[i].MissingOps = appendUniqueString(result.Backends[i].MissingOps, opName)
			result.Backends[i].MissingReasons[opName] = reason
		}
	}
	for _, op := range ops {
		entry, found := LookupExecutableOperator(op.Domain, op.Op, opset)
		if !found {
			reason := "operator is not in the closed executable registry"
			if op.Domain != onnxDefaultDomain {
				reason = fmt.Sprintf("domain %q is not executable (closed registry is default-domain only)", op.Domain)
			}
			markMissing(op.Op, reason)
			continue
		}
		if entry.KernelKind != ONNXKernelCompute {
			for i := range result.Backends {
				result.Backends[i].ExecutableOps = appendUniqueString(result.Backends[i].ExecutableOps, op.Op)
			}
			continue
		}
		node := findNodeByOp(model, op.Domain, op.Op)
		spec, inv, miss := syntheticComputeInvocation(model, node, entry, opset)
		if miss != "" {
			markMissing(op.Op, miss)
			continue
		}
		materialized, cleanup, matReason := materializeSyntheticInvocation(inv)
		if matReason != "" {
			markMissing(op.Op, matReason)
			continue
		}
		decision, explainErr := registry.Explain(spec, materialized)
		cleanup()
		supported := make(map[string]struct{})
		for _, candidate := range decision.Candidates {
			if candidate.Supported {
				supported[candidate.Name] = struct{}{}
				if idx, ok := indexByName[candidate.Name]; ok {
					result.Backends[idx].BackendKind = backendKindName(candidate.Kind)
				}
			}
		}
		for i := range result.Backends {
			name := result.Backends[i].BackendName
			if _, ok := supported[name]; ok {
				result.Backends[i].ExecutableOps = appendUniqueString(result.Backends[i].ExecutableOps, op.Op)
			} else {
				reason := "no registry backend supports the requested kernel spec"
				if explainErr != nil {
					reason = explainErr.Error()
				}
				result.Backends[i].MissingOps = appendUniqueString(result.Backends[i].MissingOps, op.Op)
				result.Backends[i].MissingReasons[op.Op] = reason
			}
		}
	}
	for i := range result.Backends {
		sort.Strings(result.Backends[i].ExecutableOps)
		sort.Strings(result.Backends[i].MissingOps)
		result.Backends[i].FullyCapable = len(result.Backends[i].MissingOps) == 0
		if result.Backends[i].FullyCapable && result.Recommended == "" {
			result.Recommended = result.Backends[i].BackendName
		}
	}
	return result, nil
}

func appendUniqueString(values []string, value string) []string {
	for _, existing := range values {
		if existing == value {
			return values
		}
	}
	return append(values, value)
}

// NegotiateCapabilities menegosiasikan model executor ini terhadap backend
// executor itu sendiri.
func (e *ONNXExecutor) NegotiateCapabilities() (ONNXCapabilityNegotiation, error) {
	if e == nil {
		return ONNXCapabilityNegotiation{}, fmt.Errorf("%w: nil ONNX executor", errs.ErrInvalidArgument)
	}
	return NegotiateONNXCapabilities(e.model, []compute.Backend{e.backend})
}

// ValidateExecutableGraph memeriksa bahwa setiap operator graf berada di
// registry tertutup untuk opset graf (negosiasi tingkat graf tanpa backend).
func ValidateExecutableGraph(model *ONNXModel) error {
	if model == nil {
		return fmt.Errorf("%w: nil ONNX model", errs.ErrInvalidArgument)
	}
	opset, ok := model.Opset(onnxDefaultDomain)
	if !ok {
		return fmt.Errorf("%w: ONNX graph has no default-domain opset import", errs.ErrInvalidSerialization)
	}
	for _, node := range model.Nodes {
		if _, found := LookupExecutableOperator(node.Domain, node.OpType, opset); !found {
			if node.Domain != onnxDefaultDomain {
				return fmt.Errorf("%w: ONNX domain %q for operator %q", errs.ErrUnsupportedOperation, node.Domain, node.OpType)
			}
			return fmt.Errorf("%w: ONNX operator %q at opset %d is not in the closed executable registry", errs.ErrUnsupportedOperation, node.OpType, opset)
		}
	}
	return nil
}
