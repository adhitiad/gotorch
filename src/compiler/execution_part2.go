package compiler

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// RunProfiled executes the plan and returns per-step execution timings.
func (e *ExecutionEngine) RunProfiled(ctx context.Context, results chan<- ExecutionResult) (ExecutionProfile, error) {
	var profile ExecutionProfile
	_, err := e.run(ctx, results, &profile)
	return profile, err
}

func (e *ExecutionEngine) run(ctx context.Context, results chan<- ExecutionResult, profile *ExecutionProfile) (map[ValueID]any, error) {
	if e == nil || e.plan == nil {
		return nil, fmt.Errorf("%w: nil engine", errs.ErrInvalidArgument)
	}
	if e.executor == nil {
		return nil, fmt.Errorf("%w: nil executor", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}

	stepResults := make(map[ValueID]any) // value id -> result value
	for id, val := range e.inputs {
		stepResults[id] = val
	}
	fail := func(err error) (map[ValueID]any, error) {
		e.closeProducedTensors(stepResults)
		return nil, err
	}
	startAll := time.Now()
	for _, step := range e.plan.Steps() {
		if err := ctx.Err(); err != nil {
			return fail(err)
		}

		inputs := make(map[ValueID]any)
		for _, inID := range step.Inputs {
			val, ok := stepResults[inID]
			if !ok {
				return fail(fmt.Errorf("%w: step %d input %d not available", errs.ErrInvalidArgument, step.ID, inID))
			}
			inputs[inID] = val
		}
		// Step tanpa input (mis. OpPlaceholder eksplisit) menerima nilai
		// seeded dengan kunci output value.
		if len(step.Inputs) == 0 {
			for _, outID := range step.Outputs {
				if val, ok := stepResults[outID]; ok {
					inputs[outID] = val
				}
			}
		}

		outputs := make(map[ValueID]any)
		start := time.Now()
		if err := e.executor.Execute(ctx, &step, inputs, outputs); err != nil {
			// Executor ownership hardening: kontrak menyerahkan umur memori ke
			// executor, namun engine menjamin pembersihan deterministik dengan
			// menutup tensor parsial yang mungkin ditinggalkan step yang gagal.
			// Tensor input pemanggil tidak pernah ditutup (keep logic sama
			// dengan closeProducedTensors); Close idempoten sehingga aman bila
			// sebuah tensor juga sudah ada di stepResults.
			e.closeProducedTensors(outputs)
			return fail(fmt.Errorf("%w: step %d (%s): %w", errs.ErrInvalidArgument, step.ID, step.Op, err))
		}
		if profile != nil {
			profile.Steps = append(profile.Steps, StepProfile{
				StepID:   step.ID,
				Op:       step.Op,
				Backend:  step.Backend,
				Duration: time.Since(start),
			})
		}

		for _, outID := range step.Outputs {
			if val, ok := outputs[outID]; ok {
				stepResults[outID] = val
			}
		}

		if results != nil {
			// Batas cancellation: pengiriman hasil tidak boleh macet saat
			// konteks dibatalkan dan tidak ada konsumen yang membaca.
			select {
			case results <- ExecutionResult{StepID: step.ID, Outputs: step.Outputs, Err: nil}:
			case <-ctx.Done():
				return fail(ctx.Err())
			}
		}
	}
	if profile != nil {
		profile.Total = time.Since(startAll)
	}
	e.outputs = stepResults
	return stepResults, nil
}

// closeProducedTensors menutup tensor hasil produksi step yang sudah terisi
// di results, kecuali pointer tensor yang juga diserahkan pemanggil sebagai
// input engine (kepemilikan tetap pada pemanggil; passthrough dapat membuat
// value hasil menunjuk tensor input yang sama). Dipakai hanya pada jalur
// gagal: pada jalur sukses hasil tetap terekspos lewat Outputs.
func (e *ExecutionEngine) closeProducedTensors(results map[ValueID]any) {
	if e == nil {
		return
	}
	keep := make(map[*tensor.Tensor]bool)
	for _, v := range e.inputs {
		if tt, ok := v.(*tensor.Tensor); ok && tt != nil {
			keep[tt] = true
		}
	}
	closed := make(map[*tensor.Tensor]bool)
	for _, v := range results {
		tt, ok := v.(*tensor.Tensor)
		if !ok || tt == nil || keep[tt] || closed[tt] {
			continue
		}
		closed[tt] = true
		_ = tt.Close()
	}
}

// Outputs returns the value map from the last successful Run. The map is owned
// by the engine and must be treated as read-only by callers.
func (e *ExecutionEngine) Outputs() map[ValueID]any {
	if e == nil || e.outputs == nil {
		return nil
	}
	out := make(map[ValueID]any, len(e.outputs))
	for k, v := range e.outputs {
		out[k] = v
	}
	return out
}

// StepExplanation is a data-safe explanation of one execution step.
type StepExplanation struct {
	StepID  NodeID              `json:"step_id"`
	Op      OpType              `json:"op"`
	Backend compute.BackendKind `json:"backend"`
	// SelectionReason adalah kode alasan terstruktur mengapa Backend dipilih
	// saat planning (coverage-match/shape-gate/work-gate/graph-marker/gpu-device).
	SelectionReason SelectionReason `json:"selection_reason,omitempty"`
	Inputs          []ValueID       `json:"inputs"`
	Outputs         []ValueID       `json:"outputs"`
	Dependencies    []NodeID        `json:"dependencies,omitempty"`
	Dependents      []NodeID        `json:"dependents,omitempty"`
	Queue           string          `json:"queue,omitempty"`
	SideEffects     bool            `json:"side_effects,omitempty"`
	WorkspaceBytes  int64           `json:"workspace_bytes,omitempty"`
	FallbackReason  string          `json:"fallback_reason,omitempty"`
}

// PlanExplanation is a data-safe execution plan explanation.
type PlanExplanation struct {
	GraphID    GraphID `json:"graph_id"`
	MaxWorkers int     `json:"max_workers"`
	// SpecializationKey adalah identitas semantik data-safe plan (fingerprint
	// graf, versi compiler/IR/pass, preferensi backend, batas worker). Kosong
	// bila fingerprint graf tidak tersedia.
	SpecializationKey string            `json:"specialization_key,omitempty"`
	CriticalPath      []NodeID          `json:"critical_path,omitempty"`
	Steps             []StepExplanation `json:"steps"`
}

// Explain returns a data-safe explanation of the execution plan, including
// per-step dependencies, queue/side-effect metadata, backend decisions with
// fallback reasons, and the critical path.
func (p *ExecutionPlan) Explain() PlanExplanation {
	if p == nil {
		return PlanExplanation{}
	}
	out := PlanExplanation{
		GraphID:           p.graphID,
		MaxWorkers:        p.maxWorkers,
		SpecializationKey: p.specializationKey,
		CriticalPath:      p.CriticalPath(),
		Steps:             make([]StepExplanation, 0, len(p.steps)),
	}
	for _, s := range p.steps {
		out.Steps = append(out.Steps, StepExplanation{
			StepID:          s.ID,
			Op:              s.Op,
			Backend:         s.Backend,
			SelectionReason: s.SelectionReason,
			Inputs:          append([]ValueID(nil), s.Inputs...),
			Outputs:         append([]ValueID(nil), s.Outputs...),
			Dependencies:    append([]NodeID(nil), s.Dependencies...),
			Dependents:      append([]NodeID(nil), s.Dependents...),
			Queue:           s.Queue,
			SideEffects:     s.SideEffects,
			WorkspaceBytes:  s.Metadata.WorkspaceBytes,
			FallbackReason:  p.fallbackReason(s),
		})
	}
	return out
}

// fallbackReason menjelaskan bila backend terpilih bukan preferensi pertama
// selector plan. String kosong berarti backend pilihan pertama yang dipakai.
func (p *ExecutionPlan) fallbackReason(step ExecutionStep) string {
	if p == nil || len(p.backendPreference) == 0 {
		return ""
	}
	preferred := p.backendPreference[0]
	if !preferred.Valid() || preferred == step.Backend {
		return ""
	}
	return fmt.Sprintf("preferred backend %s not eligible for this invocation (coverage/shape gate); fell back to %s", backendCapabilityLabel(preferred), backendCapabilityLabel(step.Backend))
}

// CriticalPath mengembalikan rantai dependensi terpanjang (terbanyak step)
// dalam plan. Tie-break deterministik: parent dan endpoint paling awal
// dalam urutan plan menang.
func (p *ExecutionPlan) CriticalPath() []NodeID {
	if p == nil || len(p.steps) == 0 {
		return nil
	}
	index := make(map[NodeID]int, len(p.steps))
	for i, step := range p.steps {
		index[step.ID] = i
	}
	depth := make([]int, len(p.steps))
	parent := make([]int, len(p.steps))
	end := 0
	for i, step := range p.steps {
		depth[i] = 1
		parent[i] = -1
		for _, depID := range step.Dependencies {
			depIdx, ok := index[depID]
			if !ok {
				continue
			}
			if depth[depIdx]+1 > depth[i] {
				depth[i] = depth[depIdx] + 1
				parent[i] = depIdx
			}
		}
		if depth[i] > depth[end] {
			end = i
		}
	}
	var reversed []NodeID
	for cur := end; cur >= 0; cur = parent[cur] {
		reversed = append(reversed, p.steps[cur].ID)
	}
	out := make([]NodeID, len(reversed))
	for i, id := range reversed {
		out[len(reversed)-1-i] = id
	}
	return out
}
