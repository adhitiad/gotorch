package compiler

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// kernelCoverageMatrix adalah matriks coverage CPU yang dipakai untuk
// mengisi metadata kapabilitas. Dibangun sekali; matriks concurrency-safe.
var kernelCoverageMatrix = compute.DefaultCPUCoverage()

// KernelMetadata adalah kontrak kernel yang dapat dieksekusi untuk satu
// execution step. Metadata diturunkan dari graph dan selector saat planning,
// bukan dari vendor API: Graph IR tetap backend-neutral, dan backend hanya
// muncul sebagai BackendKind plus label kapabilitas.
//
// Stride yang dilaporkan adalah stride contiguous row-major yang diturunkan
// dari shape output; input eksternal dengan stride lain tetap diterima
// kernel reference, tetapi dispatch memvalidasi metadata konkretnya.
type KernelMetadata struct {
	// PatternID adalah ID pola fusion untuk fused op, kosong untuk op polos.
	PatternID string
	// Operation adalah nama op compute yang didispatch.
	Operation string
	DType     dtype.DType
	Layout    tensor.Layout
	// Shape adalah shape output representatif dari step ini.
	Shape []int64
	// Strides adalah stride contiguous row-major yang diturunkan dari Shape.
	Strides []int64
	// Alignment adalah alignment elemen yang dibutuhkan (ukuran dtype).
	Alignment int64
	// Device adalah device eksekusi step ini.
	Device accelerator.Device
	// WorkspaceBytes adalah estimasi scratch kernel reference per panggilan
	// (akumulator terblokir hingga 32 baris untuk matmul; nol untuk elementwise).
	WorkspaceBytes int64
	// Deterministic menyatakan op deterministik menurut schema compiler.
	Deterministic bool
	// Backend adalah backend terpilih dari selector.
	Backend compute.BackendKind
	// Capability adalah label backend (mis. "cpu-reference").
	Capability string
	// Coverage adalah status coverage matrix untuk kombinasi ini, atau
	// "undeclared" bila tidak ada entri. Coverage adalah deklarasi, bukan
	// bukti eksekusi.
	Coverage string
}

// cloneKernelSpec menyalin KernelSpec termasuk backing array slice
// Axes/Stride/Padding/Dilation agar salinan step yang keluar dari plan
// (atau dari cache) tidak berbagi memori dengan plan aslinya.
func cloneKernelSpec(spec compute.KernelSpec) compute.KernelSpec {
	out := spec
	out.Axes = append([]int(nil), spec.Axes...)
	out.Stride = append([]int(nil), spec.Stride...)
	out.Padding = append([]int(nil), spec.Padding...)
	out.Dilation = append([]int(nil), spec.Dilation...)
	return out
}

func cloneKernelMetadata(meta KernelMetadata) KernelMetadata {
	out := meta
	out.Shape = append([]int64(nil), meta.Shape...)
	out.Strides = append([]int64(nil), meta.Strides...)
	return out
}

// contiguousStridesForShape menurunkan stride row-major contiguous. Shape
// nil menghasilkan nil; rank-0 menghasilkan slice kosong.
func contiguousStridesForShape(shape []int64) []int64 {
	if shape == nil {
		return nil
	}
	strides := make([]int64, len(shape))
	stride := int64(1)
	for i := len(shape) - 1; i >= 0; i-- {
		strides[i] = stride
		stride *= shape[i]
	}
	return strides
}

func kernelWorkspaceBytes(op OpType, outShape []int64) int64 {
	switch op {
	case OpMatMul, OpType(FusedMatMulRelu):
		// Kernel reference terstage memakai blok hingga 32 baris;
		// workspace maksimumnya 32 * cols akumulator float64 (jalur
		// batched generik memakai satu baris, jadi ini batas atas).
		if len(outShape) < 2 {
			return 0
		}
		cols := outShape[len(outShape)-1]
		if cols > math.MaxInt64/(8*32) {
			return math.MaxInt64
		}
		return cols * 8 * 32
	default:
		return 0
	}
}

func backendCapabilityLabel(kind compute.BackendKind) string {
	switch kind {
	case compute.BackendReference:
		return "cpu-reference"
	case compute.BackendSIMD:
		return "cpu-simd"
	case compute.BackendBLAS:
		return "cpu-blas"
	default:
		return "unsupported"
	}
}

func buildKernelMetadata(n *Node, spec compute.KernelSpec, backend compute.BackendKind, out *Value) KernelMetadata {
	patternID := ""
	for _, pattern := range DefaultFusionPatterns() {
		if pattern.FusedOp == n.Op {
			patternID = pattern.ID
			break
		}
	}
	deterministic := false
	if schema, ok := LookupOpSchema(n.Op); ok {
		deterministic = schema.Deterministic
	}
	alignment := int64(1)
	if out != nil {
		if size, err := out.DType.Size(); err == nil && size > 0 {
			alignment = size
		}
	}
	coverage := "undeclared"
	if entry, ok := kernelCoverageMatrix.Lookup(spec.Operation, spec.DType, spec.Layout, backend); ok {
		coverage = entry.Status.String()
	}
	var shape []int64
	var device accelerator.Device
	if out != nil {
		shape = append([]int64(nil), out.Shape...)
		device = out.Device
	}
	return KernelMetadata{
		PatternID:      patternID,
		Operation:      spec.Operation,
		DType:          spec.DType,
		Layout:         spec.Layout,
		Shape:          shape,
		Strides:        contiguousStridesForShape(shape),
		Alignment:      alignment,
		Device:         device,
		WorkspaceBytes: kernelWorkspaceBytes(n.Op, shape),
		Deterministic:  deterministic,
		Backend:        backend,
		Capability:     backendCapabilityLabel(backend),
		Coverage:       coverage,
	}
}

// KernelInvocation adalah proyeksi satu execution step menjadi invokasi
// kernel yang konkret: op/pattern, metadata kontrak, binding value, dan
// backend terpilih. Invocation tidak mengikat Graph IR ke API vendor mana pun.
type KernelInvocation struct {
	StepID   NodeID
	Op       OpType
	Metadata KernelMetadata
	Inputs   []ValueID
	Outputs  []ValueID
	Backend  compute.BackendKind
}

// KernelInvocations mengembalikan semua invokasi kernel dari plan dalam
// urutan step. Hasil adalah salinan defensif.
func (p *ExecutionPlan) KernelInvocations() []KernelInvocation {
	if p == nil {
		return nil
	}
	out := make([]KernelInvocation, 0, len(p.steps))
	for _, step := range p.steps {
		out = append(out, KernelInvocation{
			StepID:   step.ID,
			Op:       step.Op,
			Metadata: cloneKernelMetadata(step.Metadata),
			Inputs:   append([]ValueID(nil), step.Inputs...),
			Outputs:  append([]ValueID(nil), step.Outputs...),
			Backend:  step.Backend,
		})
	}
	return out
}

// nodeAttrIntSlice reads an []int (or []int64) node attribute.
func nodeAttrIntSlice(n *Node, name string) ([]int, bool, error) {
	if n == nil {
		return nil, false, nil
	}
	raw, present := n.Attrs[name]
	if !present {
		return nil, false, nil
	}
	switch values := raw.(type) {
	case []int:
		return append([]int(nil), values...), true, nil
	case []int64:
		out := make([]int, len(values))
		for i, v := range values {
			out[i] = int(v)
		}
		return out, true, nil
	default:
		return nil, true, fmt.Errorf("attr %q must be []int", name)
	}
}

// nodeAttrInt reads an int (or int64) node attribute.
func nodeAttrInt(n *Node, name string) (int, bool, error) {
	if n == nil {
		return 0, false, nil
	}
	raw, present := n.Attrs[name]
	if !present {
		return 0, false, nil
	}
	switch values := raw.(type) {
	case int:
		return values, true, nil
	case int64:
		return int(values), true, nil
	default:
		return 0, true, fmt.Errorf("attr %q must be int", name)
	}
}

// nodeAttrBool reads a bool node attribute.
func nodeAttrBool(n *Node, name string) (bool, bool, error) {
	if n == nil {
		return false, false, nil
	}
	raw, present := n.Attrs[name]
	if !present {
		return false, false, nil
	}
	b, ok := raw.(bool)
	if !ok {
		return false, true, fmt.Errorf("attr %q must be bool", name)
	}
	return b, true, nil
}

// kernelSpecFromNode builds the compute kernel spec for a graph node from
// its op, the representative dtype/layout, and its typed attributes.
// Attribute problems are left to schema validation; malformed attributes
// simply do not set optional spec fields here.
func kernelSpecFromNode(n *Node, dt dtype.DType, layout tensor.Layout) compute.KernelSpec {
	op := OpType("")
	if n != nil {
		op = n.Op
	}
	spec := compute.KernelSpec{Operation: string(op), DType: dt, Layout: layout}
	if n == nil {
		return spec
	}
	switch op {
	case OpSumAxes, OpMeanAxes:
		if axes, present, err := nodeAttrIntSlice(n, AttrAxes); err == nil && present {
			spec.Axes = axes
		}
		if keep, present, err := nodeAttrBool(n, AttrKeepDims); err == nil && present {
			spec.KeepDims = keep
		}
	case OpTranspose:
		if perm, present, err := nodeAttrIntSlice(n, AttrPerm); err == nil && present {
			spec.Axes = perm
		}
	case OpSoftmax, OpConcat:
		if axis, present, err := nodeAttrInt(n, AttrAxis); err == nil && present {
			spec.Axes = []int{axis}
		}
	case OpConv2D:
		if values, present, err := nodeAttrIntSlice(n, AttrStride); err == nil && present {
			spec.Stride = values
		}
		if values, present, err := nodeAttrIntSlice(n, AttrPadding); err == nil && present {
			spec.Padding = values
		}
		if values, present, err := nodeAttrIntSlice(n, AttrDilation); err == nil && present {
			spec.Dilation = values
		}
		if groups, present, err := nodeAttrInt(n, AttrGroups); err == nil && present {
			spec.Groups = groups
		}
	}
	return spec
}

// ValidateKernelArguments memvalidasi spec dan semua argumen invocation
// (metadata, storage offset, dan rentang byte strided) sebelum dispatch.
// Kernel tidak boleh dijalankan bila validasi ini gagal.
func ValidateKernelArguments(spec compute.KernelSpec, call compute.Invocation) error {
	if err := spec.Validate(); err != nil {
		return err
	}
	if err := call.Validate(); err != nil {
		return fmt.Errorf("%w: kernel arguments: %v", errs.ErrInvalidArgument, err)
	}
	return nil
}

// WorkspaceBytes mengembalikan total workspace per-invocation semua step
// plan (jumlah KernelMetadata.WorkspaceBytes yang ter-overflow checked).
// Workspace adalah scratch internal kernel reference yang hidup hanya
// selama satu panggilan Execute; nilai ini adalah estimasi perencanaan,
// bukan alokasi yang dipertahankan antar-step.
func (p *ExecutionPlan) WorkspaceBytes() (int64, error) {
	if p == nil {
		return 0, fmt.Errorf("%w: nil execution plan", errs.ErrInvalidArgument)
	}
	total := int64(0)
	for _, step := range p.steps {
		if step.Metadata.WorkspaceBytes > math.MaxInt64-total {
			return 0, fmt.Errorf("%w: total kernel workspace overflows int64", errs.ErrInvalidArgument)
		}
		total += step.Metadata.WorkspaceBytes
	}
	return total, nil
}

// StepDispatchExplanation adalah penjelasan dispatch yang aman-data untuk
// satu step: kernel yang dipilih plan, kapabilitasnya, workspace, dan
// verdict dukungan pada level plan. Verdict konkret per tensor tetap
// ditegakkan saat dispatch.
type StepDispatchExplanation struct {
	StepID         NodeID              `json:"step_id"`
	Op             OpType              `json:"op"`
	PatternID      string              `json:"pattern_id,omitempty"`
	Operation      string              `json:"operation"`
	Backend        compute.BackendKind `json:"backend"`
	Capability     string              `json:"capability"`
	Coverage       string              `json:"coverage"`
	Deterministic  bool                `json:"deterministic"`
	WorkspaceBytes int64               `json:"workspace_bytes"`
	Supported      bool                `json:"supported"`
	Reason         string              `json:"reason"`
	FallbackReason string              `json:"fallback_reason,omitempty"`
}

// PlanDispatchExplanation merangkum penjelasan dispatch seluruh plan.
type PlanDispatchExplanation struct {
	GraphID GraphID                   `json:"graph_id"`
	Steps   []StepDispatchExplanation `json:"steps"`
}

// ExplainDispatch mengembalikan penjelasan dispatch level-plan untuk semua
// step. Tidak ada nilai tensor yang disertakan.
func (p *ExecutionPlan) ExplainDispatch() PlanDispatchExplanation {
	if p == nil {
		return PlanDispatchExplanation{}
	}
	out := PlanDispatchExplanation{GraphID: p.graphID, Steps: make([]StepDispatchExplanation, 0, len(p.steps))}
	for _, step := range p.steps {
		meta := step.Metadata
		supported, reason := dispatchSupported(meta)
		out.Steps = append(out.Steps, StepDispatchExplanation{
			StepID:         step.ID,
			Op:             step.Op,
			PatternID:      meta.PatternID,
			Operation:      meta.Operation,
			Backend:        meta.Backend,
			Capability:     meta.Capability,
			Coverage:       meta.Coverage,
			Deterministic:  meta.Deterministic,
			WorkspaceBytes: meta.WorkspaceBytes,
			Supported:      supported,
			Reason:         reason,
			FallbackReason: p.fallbackReason(step),
		})
	}
	return out
}

func dispatchSupported(meta KernelMetadata) (bool, string) {
	op := OpType(meta.Operation)
	if isGraphMarkerOp(op) {
		return true, "graph marker executes as passthrough"
	}
	if meta.Backend == gpuBackendKind() {
		if meta.Device.Kind != accelerator.DeviceKindCPU && meta.Device.Kind.Valid() {
			return true, "gpu backend selected for non-CPU device"
		}
		return false, "gpu backend requires a non-CPU device"
	}
	entry, ok := kernelCoverageMatrix.Lookup(meta.Operation, meta.DType, meta.Layout, meta.Backend)
	if !ok {
		return false, "selected backend has no documented coverage for this operation"
	}
	if meta.Backend == compute.BackendSIMD && !outputNumelAtLeast(meta.Shape, simdMinOutputElements) {
		return false, "output below SIMD minimum elements"
	}
	_ = entry
	return true, "documented coverage for operation/dtype/layout"
}
