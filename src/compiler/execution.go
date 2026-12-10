// Package compiler defines the typed graph intermediate representation (IR)
// for P7. This file implements execution planning, per-value metadata, and the
// serial execution engine: converting a validated graph into an executable
// plan with bounded worker scheduling.
package compiler

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// ExecutionStep is a single executable unit: a node (or fused node) with its
// resolved kernel backend and input/output value bindings. Metadata carries
// the full kernel contract (pattern, shape/strides, alignment, workspace,
// determinism, capability) derived during planning; Steps() returns it
// deep-copied so callers cannot mutate the immutable plan.
type ExecutionStep struct {
	ID       NodeID
	Op       OpType
	Inputs   []ValueID
	Outputs  []ValueID
	Kernel   compute.KernelSpec
	Backend  compute.BackendKind
	Metadata KernelMetadata
	// Dependencies adalah step producer dari input step ini (urutan input,
	// tanpa duplikat). Dependents adalah kebalikannya dari sudut step ini.
	Dependencies []NodeID
	Dependents   []NodeID
	// Queue adalah kunci stream/antrean step ini (device-nya). Step pada
	// queue yang sama berbagi domain sinkronisasi device.
	Queue string
	// SideEffects menandai step yang tidak boleh diurutkan ulang relatif
	// terhadap step side-effect lain oleh scheduler paralel.
	SideEffects bool
}

// ExecutionPlan is an ordered, bounded execution plan for a graph. It contains
// the ordered list of executable steps and their resource bounds. The plan is
// immutable after construction and safe for concurrent consumption.
type ExecutionPlan struct {
	graphID           GraphID
	steps             []ExecutionStep
	values            map[ValueID]*ValueInfo
	maxWorkers        int
	backendPreference []compute.BackendKind
}

// ValueInfo tracks runtime metadata for a value: producer/consumer nodes and
// whether the value is a graph output (retained) or intermediate (releasable).
type ValueInfo struct {
	ID        ValueID
	DType     dtype.DType
	Shape     []int64
	Layout    tensor.Layout
	Producer  NodeID
	Consumers []NodeID
	IsOutput  bool
	RefCount  int
	Device    accelerator.Device // execution device for this value
}

// NewExecutionPlan builds an execution plan from a validated graph. It assigns
// each node a kernel via the provided selector and orders steps topologically.
// maxWorkers bounds the number of concurrently executable steps.
func NewExecutionPlan(g *Graph, selector *KernelSelector, maxWorkers int) (*ExecutionPlan, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if err := g.ValidateSemantics(); err != nil {
		return nil, err
	}
	if selector == nil {
		selector = NewKernelSelector(nil)
	}
	if maxWorkers < 1 {
		maxWorkers = 1
	}

	// Topological order: process nodes in graph insertion order (already a
	// valid topological order because edges only point from producers to
	// consumers added later).
	nodes := g.Nodes()

	// Compute value reference counts: how many consumers each value has.
	valueRefCount := make(map[ValueID]int)
	for _, n := range nodes {
		for _, in := range n.Inputs {
			valueRefCount[in.ID]++
		}
	}

	steps := make([]ExecutionStep, 0, len(nodes))
	values := make(map[ValueID]*ValueInfo, len(g.Values()))

	for _, n := range nodes {
		// Select kernel for this node's operation using the first output's
		// dtype/layout and device as the representative signature.
		out := n.Outputs[0]
		spec := kernelSpecFromNode(n, out.DType, out.EffectiveLayout())
		inShapes := make([][]int64, len(n.Inputs))
		for i, in := range n.Inputs {
			inShapes[i] = in.Shape
		}
		backend, err := selector.selectForInvocation(spec, out.Device, out.Shape, inShapes)
		if err != nil {
			return nil, fmt.Errorf("%w: node %d (%s): %w", errs.ErrInvalidArgument, n.ID, n.Op, err)
		}

		step := ExecutionStep{
			ID:       n.ID,
			Op:       n.Op,
			Inputs:   make([]ValueID, 0, len(n.Inputs)),
			Outputs:  make([]ValueID, 0, len(n.Outputs)),
			Kernel:   spec,
			Backend:  backend,
			Metadata: buildKernelMetadata(n, spec, backend, out),
		}
		for _, in := range n.Inputs {
			step.Inputs = append(step.Inputs, in.ID)
		}
		for _, out := range n.Outputs {
			step.Outputs = append(step.Outputs, out.ID)
		}
		steps = append(steps, step)

		// Record value info.
		for _, out := range n.Outputs {
			values[out.ID] = &ValueInfo{
				ID:        out.ID,
				DType:     out.DType,
				Shape:     append([]int64(nil), out.Shape...),
				Layout:    out.EffectiveLayout(),
				Producer:  n.ID,
				Consumers: nil, // filled below
				IsOutput:  false,
				RefCount:  valueRefCount[out.ID],
				Device:    out.Device,
			}
		}
	}

	// Populate consumers and mark output values (produced but not consumed).
	for _, n := range nodes {
		for _, in := range n.Inputs {
			if info, ok := values[in.ID]; ok {
				info.Consumers = append(info.Consumers, n.ID)
			}
		}
		for _, out := range n.Outputs {
			if info, ok := values[out.ID]; ok {
				if info.RefCount == 0 {
					info.IsOutput = true
				}
			}
		}
	}

	// Populate dependency metadata: producer steps of every input,
	// consumer steps of every output, the device queue key, and the
	// side-effect flag from the originating node. Steps are in node order,
	// so index i corresponds to nodes[i].
	producerByValue := make(map[ValueID]NodeID, len(values))
	for _, step := range steps {
		for _, outID := range step.Outputs {
			producerByValue[outID] = step.ID
		}
	}
	for i := range steps {
		step := &steps[i]
		seenDep := make(map[NodeID]bool)
		for _, inID := range step.Inputs {
			if dep, ok := producerByValue[inID]; ok && dep != step.ID && !seenDep[dep] {
				seenDep[dep] = true
				step.Dependencies = append(step.Dependencies, dep)
			}
		}
		seenDependent := make(map[NodeID]bool)
		for _, outID := range step.Outputs {
			if info, ok := values[outID]; ok {
				for _, consumer := range info.Consumers {
					if consumer != step.ID && !seenDependent[consumer] {
						seenDependent[consumer] = true
						step.Dependents = append(step.Dependents, consumer)
					}
				}
			}
		}
		step.Queue = step.Metadata.Device.String()
		if i < len(nodes) {
			step.SideEffects = nodeHasSideEffect(nodes[i])
		}
	}

	return &ExecutionPlan{
		graphID:           g.GraphID(),
		steps:             steps,
		values:            values,
		maxWorkers:        maxWorkers,
		backendPreference: append([]compute.BackendKind(nil), selector.preference...),
	}, nil
}

// LowerGraph is the single-entry lowering path for a structurally valid graph
// whose node outputs may still have unknown dtype/shape. It runs shape/type
// inference, commits the inferred metadata atomically, validates the graph, and
// builds an execution plan. Use NewExecutionPlan directly only when the graph
// has already been inferred and validated.
func LowerGraph(g *Graph, selector *KernelSelector, maxWorkers int) (*ExecutionPlan, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if err := AssignInferredOutputs(g); err != nil {
		return nil, err
	}
	return NewExecutionPlan(g, selector, maxWorkers)
}

// Steps returns the execution steps in order. Each call returns a defensive
// copy of the step and its input/output ID slices, so callers cannot mutate the
// immutable plan through the result.
func (p *ExecutionPlan) Steps() []ExecutionStep {
	if p == nil {
		return nil
	}
	out := make([]ExecutionStep, 0, len(p.steps))
	for _, step := range p.steps {
		copied := step
		copied.Kernel = cloneKernelSpec(step.Kernel)
		copied.Inputs = append([]ValueID(nil), step.Inputs...)
		copied.Outputs = append([]ValueID(nil), step.Outputs...)
		copied.Dependencies = append([]NodeID(nil), step.Dependencies...)
		copied.Dependents = append([]NodeID(nil), step.Dependents...)
		copied.Metadata = cloneKernelMetadata(step.Metadata)
		out = append(out, copied)
	}
	return out
}

// Values returns the value info map.
func (p *ExecutionPlan) Values() map[ValueID]*ValueInfo {
	if p == nil {
		return nil
	}
	out := make(map[ValueID]*ValueInfo, len(p.values))
	for k, v := range p.values {
		info := &ValueInfo{
			ID:        v.ID,
			DType:     v.DType,
			Shape:     append([]int64(nil), v.Shape...),
			Layout:    v.Layout,
			Producer:  v.Producer,
			Consumers: append([]NodeID(nil), v.Consumers...),
			IsOutput:  v.IsOutput,
			RefCount:  v.RefCount,
			Device:    v.Device,
		}
		out[k] = info
	}
	return out
}

// MaxWorkers returns the configured maximum concurrent workers.
func (p *ExecutionPlan) MaxWorkers() int {
	if p == nil {
		return 0
	}
	return p.maxWorkers
}

// Len returns the number of execution steps.
func (p *ExecutionPlan) Len() int {
	if p == nil {
		return 0
	}
	return len(p.steps)
}

// SortedStepIDs returns step IDs in execution order.
func (p *ExecutionPlan) SortedStepIDs() []NodeID {
	if p == nil {
		return nil
	}
	out := make([]NodeID, 0, len(p.steps))
	for _, s := range p.steps {
		out = append(out, s.ID)
	}
	return out
}

// GraphID returns the graph identity this plan was built from.
func (p *ExecutionPlan) GraphID() GraphID {
	if p == nil {
		return 0
	}
	return p.graphID
}

// ExecutionResult is the result of executing a single step.
type ExecutionResult struct {
	StepID  NodeID
	Outputs []ValueID
	Err     error
}

// Executor executes a single batch step. Implementations bind kernel execution
// to tensor storage and manage memory lifetimes.
type Executor interface {
	Execute(ctx context.Context, step *ExecutionStep, inputs map[ValueID]any, outputs map[ValueID]any) error
}

// ExecutionEngine executes an ExecutionPlan using the provided executor. It
// honors context cancellation and executes steps sequentially in plan order.
// The plan's worker bound is exposed for parallel executors; this engine keeps
// executor calls serial so non-thread-safe executors remain valid.
type ExecutionEngine struct {
	plan       *ExecutionPlan
	executor   Executor
	maxWorkers int
	inputs     map[ValueID]any
	outputs    map[ValueID]any
}

// NewExecutionEngine creates an execution engine for the given plan and
// executor.
func NewExecutionEngine(plan *ExecutionPlan, executor Executor) *ExecutionEngine {
	return &ExecutionEngine{
		plan:       plan,
		executor:   executor,
		maxWorkers: plan.MaxWorkers(),
		inputs:     make(map[ValueID]any),
	}
}

// SetInputValue sets an input value for a given value ID. This is used to
// provide input values that are not produced by any node in the graph.
func (e *ExecutionEngine) SetInputValue(id ValueID, value any) {
	if e.inputs == nil {
		e.inputs = make(map[ValueID]any)
	}
	e.inputs[id] = value
}

// StepProfile records execution timing for a single step.
type StepProfile struct {
	StepID   NodeID
	Op       OpType
	Backend  compute.BackendKind
	Duration time.Duration
}

// ExecutionProfile records execution timings for a plan run.
type ExecutionProfile struct {
	Steps []StepProfile
	Total time.Duration
}

// Run executes the plan step-by-step in order. Context cancellation aborts
// execution and returns the error. Results are sent to results channel if
// non-nil.
func (e *ExecutionEngine) Run(ctx context.Context, results chan<- ExecutionResult) error {
	_, err := e.run(ctx, results, nil)
	return err
}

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
	StepID         NodeID              `json:"step_id"`
	Op             OpType              `json:"op"`
	Backend        compute.BackendKind `json:"backend"`
	Inputs         []ValueID           `json:"inputs"`
	Outputs        []ValueID           `json:"outputs"`
	Dependencies   []NodeID            `json:"dependencies,omitempty"`
	Dependents     []NodeID            `json:"dependents,omitempty"`
	Queue          string              `json:"queue,omitempty"`
	SideEffects    bool                `json:"side_effects,omitempty"`
	WorkspaceBytes int64               `json:"workspace_bytes,omitempty"`
	FallbackReason string              `json:"fallback_reason,omitempty"`
}

// PlanExplanation is a data-safe execution plan explanation.
type PlanExplanation struct {
	GraphID      GraphID           `json:"graph_id"`
	MaxWorkers   int               `json:"max_workers"`
	CriticalPath []NodeID          `json:"critical_path,omitempty"`
	Steps        []StepExplanation `json:"steps"`
}

// Explain returns a data-safe explanation of the execution plan, including
// per-step dependencies, queue/side-effect metadata, backend decisions with
// fallback reasons, and the critical path.
func (p *ExecutionPlan) Explain() PlanExplanation {
	if p == nil {
		return PlanExplanation{}
	}
	out := PlanExplanation{
		GraphID:      p.graphID,
		MaxWorkers:   p.maxWorkers,
		CriticalPath: p.CriticalPath(),
		Steps:        make([]StepExplanation, 0, len(p.steps)),
	}
	for _, s := range p.steps {
		out.Steps = append(out.Steps, StepExplanation{
			StepID:         s.ID,
			Op:             s.Op,
			Backend:        s.Backend,
			Inputs:         append([]ValueID(nil), s.Inputs...),
			Outputs:        append([]ValueID(nil), s.Outputs...),
			Dependencies:   append([]NodeID(nil), s.Dependencies...),
			Dependents:     append([]NodeID(nil), s.Dependents...),
			Queue:          s.Queue,
			SideEffects:    s.SideEffects,
			WorkspaceBytes: s.Metadata.WorkspaceBytes,
			FallbackReason: p.fallbackReason(s),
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
