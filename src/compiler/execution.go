// Package compiler defines the typed graph intermediate representation (IR)
// for P7. This file implements execution planning and kernel selection:
// converting a validated graph into an executable plan with bounded worker
// scheduling and kernel selection based on dtype/layout/backend compatibility.
package compiler

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// BackendPreference is the preferred backend kind for execution. Lower values
// are preferred first. The default order is Reference -> SIMD -> BLAS.
type BackendPreference []compute.BackendKind

// DefaultBackendPreference returns the default backend preference order.
func DefaultBackendPreference() BackendPreference {
	return BackendPreference{
		compute.BackendReference,
		compute.BackendSIMD,
		compute.BackendBLAS,
	}
}

// KernelSelector selects the optimal backend kernel for each operation based on
// dtype/layout/backend compatibility and device placement. It is stateless and
// safe for concurrent calls after construction.
type KernelSelector struct {
	preference BackendPreference
}

// NewKernelSelector creates a kernel selector with the given backend preference.
func NewKernelSelector(preference BackendPreference) *KernelSelector {
	if preference == nil {
		preference = DefaultBackendPreference()
	}
	return &KernelSelector{preference: preference}
}

// Select selects the best backend for the given kernel spec and device placement.
// It returns the first supported backend in preference order whose capabilities
// match the operation's dtype/layout and the target device.
func (s *KernelSelector) Select(spec compute.KernelSpec, device accelerator.Device) (compute.BackendKind, error) {
	if err := spec.Validate(); err != nil {
		return compute.BackendInvalid, err
	}
	for _, bk := range s.preference {
		if !bk.Valid() {
			continue
		}
		if s.supports(bk, spec, device) {
			return bk, nil
		}
	}
	return compute.BackendInvalid, fmt.Errorf("%w: no backend supports op=%q dtype=%v layout=%v on device=%v", errs.ErrUnsupportedBackend, spec.Operation, spec.DType, spec.Layout, device)
}

// supports reports whether backend bk can execute the given kernel spec on the target device.
func (s *KernelSelector) supports(bk compute.BackendKind, spec compute.KernelSpec, device accelerator.Device) bool {
	// GPU backend only available for non-CPU devices with gotorch_gpu build tag
	if bk == gpuBackendKind() {
		return device.Kind != accelerator.DeviceKindCPU &&
			(spec.DType == dtype.Float32 || spec.DType == dtype.Float64)
	}
	// Zero device (invalid) defaults to CPU for backward compatibility
	isCPU := device.Kind == accelerator.DeviceKindCPU || !device.Kind.Valid()
	switch bk {
	case compute.BackendReference:
		// Reference backend supports all dtypes/layouts on CPU.
		return isCPU
	case compute.BackendSIMD:
		return isCPU && (spec.DType == dtype.Float32 || spec.DType == dtype.Float64)
	case compute.BackendBLAS:
		return isCPU && (spec.DType == dtype.Float32 || spec.DType == dtype.Float64)
	default:
		return false
	}
}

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
	if err := g.ValidateWithArity(); err != nil {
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

// Steps returns the execution steps in order.
func (p *ExecutionPlan) Steps() []ExecutionStep {
	if p == nil {
		return nil
	}
	out := make([]ExecutionStep, 0, len(p.steps))
	out = append(out, p.steps...)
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
// honors context cancellation and bounds concurrent execution to maxWorkers.
type ExecutionEngine struct {
	plan       *ExecutionPlan
	executor   Executor
	maxWorkers int
	inputs     map[ValueID]any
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

// Run executes the plan step-by-step in order. Context cancellation aborts
// execution and returns the error. Results are sent to results channel if
// non-nil.
func (e *ExecutionEngine) Run(ctx context.Context, results chan<- ExecutionResult) error {
	if e == nil || e.plan == nil {
		return fmt.Errorf("%w: nil engine", errs.ErrInvalidArgument)
	}
	if e.executor == nil {
		return fmt.Errorf("%w: nil executor", errs.ErrInvalidArgument)
	}

	stepResults := make(map[ValueID]any) // value id -> result value
	// Initialize step results with input values
	for id, val := range e.inputs {
		stepResults[id] = val
	}
	for _, step := range e.plan.Steps() {
		if err := ctx.Err(); err != nil {
			return err
		}

		// Build input map from previously computed results.
		inputs := make(map[ValueID]any)
		for _, inID := range step.Inputs {
			val, ok := stepResults[inID]
			if !ok {
				return fmt.Errorf("%w: step %d input %d not available", errs.ErrInvalidArgument, step.ID, inID)
			}
			inputs[inID] = val
		}

		outputs := make(map[ValueID]any)
		if err := e.executor.Execute(ctx, &step, inputs, outputs); err != nil {
			return fmt.Errorf("%w: step %d (%s): %w", errs.ErrInvalidArgument, step.ID, step.Op, err)
		}

		// Store outputs for downstream consumers.
		for _, outID := range step.Outputs {
			if val, ok := outputs[outID]; ok {
				stepResults[outID] = val
			}
		}

		if results != nil {
			results <- ExecutionResult{StepID: step.ID, Outputs: step.Outputs, Err: nil}
		}
	}
	return nil
}
