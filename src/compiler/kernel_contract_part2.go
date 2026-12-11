package compiler

import (
	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/compute"
)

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
