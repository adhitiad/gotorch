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
	ID      NodeID
	Op      OpType
	Inputs  []ValueID
	Outputs []ValueID
	Kernel  compute.KernelSpec
	Backend compute.BackendKind
	// SelectionReason adalah kode alasan terstruktur mengapa Backend dipilih
	// saat planning (lihat SelectionReason di selector.go).
	SelectionReason SelectionReason
	Metadata        KernelMetadata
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
	// specializationKey adalah identitas semantik data-safe untuk
	// spesialisasi plan ini (fingerprint graf, versi compiler/IR/pass,
	// preferensi backend, batas worker). Kosong bila fingerprint gagal.
	specializationKey string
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
		backend, reason, err := selector.selectForInvocationWithReason(spec, out.Device, out.Shape, inShapes)
		if err != nil {
			return nil, fmt.Errorf("%w: node %d (%s): %w", errs.ErrInvalidArgument, n.ID, n.Op, err)
		}

		step := ExecutionStep{
			ID:              n.ID,
			Op:              n.Op,
			Inputs:          make([]ValueID, 0, len(n.Inputs)),
			Outputs:         make([]ValueID, 0, len(n.Outputs)),
			Kernel:          spec,
			Backend:         backend,
			SelectionReason: reason,
			Metadata:        buildKernelMetadata(n, spec, backend, out),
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

	preference := append([]compute.BackendKind(nil), selector.preference...)
	// Identitas spesialisasi memakai builder identitas cache semantik yang
	// sama (registry nil: identitas kernel dari preferensi) sehingga tidak ada
	// format identitas kedua yang bisa menyimpang.
	specializationKey := ""
	if key, keyErr := buildSemanticCacheKey(g, CompileCacheOptions{BackendPreference: preference, MaxWorkers: maxWorkers}, nil, preference, maxWorkers); keyErr == nil {
		specializationKey = key.CompileCacheKeyString()
	}
	return &ExecutionPlan{
		graphID:           g.GraphID(),
		steps:             steps,
		values:            values,
		maxWorkers:        maxWorkers,
		backendPreference: preference,
		specializationKey: specializationKey,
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
