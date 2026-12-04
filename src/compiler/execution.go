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
// resolved kernel backend and input/output value bindings.
type ExecutionStep struct {
	ID      NodeID
	Op      OpType
	Inputs  []ValueID
	Outputs []ValueID
	Kernel  compute.KernelSpec
	Backend compute.BackendKind
}

// ExecutionPlan is an ordered, bounded execution plan for a graph. It contains
// the ordered list of executable steps and their resource bounds. The plan is
// immutable after construction and safe for concurrent consumption.
type ExecutionPlan struct {
	graphID    GraphID
	steps      []ExecutionStep
	values     map[ValueID]*ValueInfo
	maxWorkers int
}

// ValueInfo tracks runtime metadata for a value: producer/consumer nodes and
// whether the value is a graph output (retained) or intermediate (releasable).
type ValueInfo struct {
	ID        ValueID
	DType     dtype.DType
	Shape     []int64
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
		spec := compute.KernelSpec{
			Operation: string(n.Op),
			DType:     out.DType,
			Layout:    tensor.LayoutContiguous,
		}
		backend, err := selector.Select(spec, out.Device)
		if err != nil {
			return nil, fmt.Errorf("%w: node %d (%s): %w", errs.ErrInvalidArgument, n.ID, n.Op, err)
		}

		step := ExecutionStep{
			ID:      n.ID,
			Op:      n.Op,
			Inputs:  make([]ValueID, 0, len(n.Inputs)),
			Outputs: make([]ValueID, 0, len(n.Outputs)),
			Kernel:  spec,
			Backend: backend,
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

	return &ExecutionPlan{
		graphID:    g.GraphID(),
		steps:      steps,
		values:     values,
		maxWorkers: maxWorkers,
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
		copied.Inputs = append([]ValueID(nil), step.Inputs...)
		copied.Outputs = append([]ValueID(nil), step.Outputs...)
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
	startAll := time.Now()
	for _, step := range e.plan.Steps() {
		if err := ctx.Err(); err != nil {
			return nil, err
		}

		inputs := make(map[ValueID]any)
		for _, inID := range step.Inputs {
			val, ok := stepResults[inID]
			if !ok {
				return nil, fmt.Errorf("%w: step %d input %d not available", errs.ErrInvalidArgument, step.ID, inID)
			}
			inputs[inID] = val
		}

		outputs := make(map[ValueID]any)
		start := time.Now()
		if err := e.executor.Execute(ctx, &step, inputs, outputs); err != nil {
			return nil, fmt.Errorf("%w: step %d (%s): %w", errs.ErrInvalidArgument, step.ID, step.Op, err)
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
			results <- ExecutionResult{StepID: step.ID, Outputs: step.Outputs, Err: nil}
		}
	}
	if profile != nil {
		profile.Total = time.Since(startAll)
	}
	e.outputs = stepResults
	return stepResults, nil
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
	Inputs  []ValueID           `json:"inputs"`
	Outputs []ValueID           `json:"outputs"`
}

// PlanExplanation is a data-safe execution plan explanation.
type PlanExplanation struct {
	GraphID    GraphID           `json:"graph_id"`
	MaxWorkers int               `json:"max_workers"`
	Steps      []StepExplanation `json:"steps"`
}

// Explain returns a data-safe explanation of the execution plan.
func (p *ExecutionPlan) Explain() PlanExplanation {
	if p == nil {
		return PlanExplanation{}
	}
	out := PlanExplanation{GraphID: p.graphID, MaxWorkers: p.maxWorkers, Steps: make([]StepExplanation, 0, len(p.steps))}
	for _, s := range p.steps {
		out.Steps = append(out.Steps, StepExplanation{
			StepID:  s.ID,
			Op:      s.Op,
			Backend: s.Backend,
			Inputs:  append([]ValueID(nil), s.Inputs...),
			Outputs: append([]ValueID(nil), s.Outputs...),
		})
	}
	return out
}
