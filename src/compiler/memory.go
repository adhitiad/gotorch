// Package compiler defines the typed graph intermediate representation (IR)
// for P7. This file implements memory planning: tracking tensor lifetimes,
// bounding concurrent memory usage, and determining when buffers can be
// reused or released.
package compiler

import (
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// ValuePlan describes the memory plan for a single value.
type ValuePlan struct {
	ID          ValueID
	DType       dtype.DType
	Shape       []int64
	ElementSize int64
	Producer    NodeID
	Consumers   []NodeID
	IsOutput    bool
	RefCount    int
	AllocatorID int64
	ReuseFrom   ValueID
	LiveRange   [2]int64 // [firstUse, lastUse] step indices
}

// MemoryPlan describes the memory layout and reuse plan for a graph.
type MemoryPlan struct {
	graphID    GraphID
	values     map[ValueID]*ValuePlan
	steps      []ExecutionStep
	maxWorkers int
}

// NewMemoryPlan builds a memory plan from an execution plan. It assigns each
// value an allocator slot; values whose live ranges do not overlap may share
// the same allocator slot.
func NewMemoryPlan(g *Graph, plan *ExecutionPlan) (*MemoryPlan, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if plan == nil {
		return nil, fmt.Errorf("%w: nil plan", errs.ErrInvalidArgument)
	}
	if err := g.ValidateWithArity(); err != nil {
		return nil, err
	}

	values := make(map[ValueID]*ValuePlan, len(g.Values()))
	for _, v := range g.Values() {
		elemSize, err := v.DType.Size()
		if err != nil {
			return nil, fmt.Errorf("%w: value %d: %w", errs.ErrInvalidArgument, v.ID, err)
		}
		var producer NodeID
		if v.From != nil {
			producer = v.From.ID
		}
		values[v.ID] = &ValuePlan{
			ID:          v.ID,
			DType:       v.DType,
			Shape:       append([]int64(nil), v.Shape...),
			ElementSize: elemSize,
			Producer:    producer,
			Consumers:   nil,
			IsOutput:    false,
			RefCount:    0, // filled during step iteration below
			AllocatorID: -1,
			ReuseFrom:   -1,
			LiveRange:   [2]int64{-1, -1},
		}
	}

	// Collect consumers and live ranges from steps.
	for _, step := range plan.Steps() {
		stepIdx := int64(step.ID)
		for _, outID := range step.Outputs {
			if vi, ok := values[outID]; ok {
				vi.Producer = step.ID
				if vi.LiveRange[0] == -1 || stepIdx < vi.LiveRange[0] {
					vi.LiveRange[0] = stepIdx
				}
				if stepIdx > vi.LiveRange[1] {
					vi.LiveRange[1] = stepIdx
				}
			}
		}
		for _, inID := range step.Inputs {
			if vi, ok := values[inID]; ok {
				vi.Consumers = append(vi.Consumers, step.ID)
			}
		}
	}

	// Assign allocator IDs via greedy interval graph coloring: values whose
	// live ranges overlap must use different slots.
	order := make([]ValueID, 0, len(values))
	for id := range values {
		order = append(order, id)
	}
	sort.Slice(order, func(i, j int) bool {
		return values[order[i]].LiveRange[0] < values[order[j]].LiveRange[0]
	})

	allocatorID := int64(0)
	activeAllocators := make(map[int64]int64) // allocatorID -> lastUse
	for _, id := range order {
		vi := values[id]
		if vi.LiveRange[0] == -1 {
			continue // no live range
		}
		assigned := int64(-1)
		for aid, lastUse := range activeAllocators {
			if vi.LiveRange[0] > lastUse {
				assigned = aid
				break
			}
		}
		if assigned == -1 {
			assigned = allocatorID
			allocatorID++
		}
		vi.AllocatorID = assigned
		activeAllocators[assigned] = vi.LiveRange[1]
	}

	return &MemoryPlan{
		graphID:    g.GraphID(),
		values:     values,
		steps:      plan.Steps(),
		maxWorkers: plan.MaxWorkers(),
	}, nil
}

// AllocatorID returns the allocator slot assigned to the given value ID.
func (p *MemoryPlan) AllocatorID(id ValueID) int64 {
	if p == nil || p.values == nil {
		return -1
	}
	if v, ok := p.values[id]; ok {
		return v.AllocatorID
	}
	return -1
}

// LiveRange returns the [firstUse, lastUse] step indices for the given value ID.
func (p *MemoryPlan) LiveRange(id ValueID) [2]int64 {
	if p == nil || p.values == nil {
		return [2]int64{-1, -1}
	}
	if v, ok := p.values[id]; ok {
		return v.LiveRange
	}
	return [2]int64{-1, -1}
}

// MaxAllocators returns the maximum number of simultaneously live allocators.
func (p *MemoryPlan) MaxAllocators() int {
	if p == nil {
		return 0
	}
	inUse := make(map[int64]bool)
	for _, v := range p.values {
		if vi, ok := p.values[v.ID]; ok && vi.LiveRange[0] != -1 {
			inUse[vi.AllocatorID] = true
		}
	}
	return len(inUse)
}

// TotalBytes returns the sum of element sizes across all values.
func (p *MemoryPlan) TotalBytes() int64 {
	if p == nil {
		return 0
	}
	total := int64(0)
	for _, v := range p.values {
		total += v.ElementSize * int64(len(v.Shape))
	}
	return total
}

// PeakBytes returns an upper bound on memory usage at peak concurrency.
func (p *MemoryPlan) PeakBytes() int64 {
	if p == nil {
		return 0
	}
	total := int64(0)
	for _, v := range p.values {
		total += v.ElementSize * int64(len(v.Shape))
	}
	return total
}
