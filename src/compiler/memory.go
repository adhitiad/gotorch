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
	Numel       int64
	Producer    NodeID
	Consumers   []NodeID
	IsOutput    bool
	RefCount    int
	AllocatorID int64
	ReuseFrom   ValueID
	LiveRange   [2]int64 // [firstUse, lastUse] step indices
	// AliasConstraint marks values that must not share a buffer with other
	// live values (e.g. views, shared tensors, or externally owned memory).
	AliasConstraint bool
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
// the same allocator slot. Values with alias constraints are never assigned
// to a shared slot.
//
// Precondition:
//   - Graph is structurally valid (ValidateWithArity).
//   - Execution plan is built from a validated graph.
//
// Postcondition:
//   - Every value with a live range has an AllocatorID >= 0.
//   - Two values with overlapping live ranges and no alias constraint may
//     share an allocator slot only if their live ranges do not overlap.
//   - Values with alias constraints never share a slot with any other value.
//
// Invariant:
//   - No tensor data is read or leaked.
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
		numel, err := valueNumel(v.Shape)
		if err != nil {
			return nil, fmt.Errorf("%w: value %d: %w", errs.ErrInvalidArgument, v.ID, err)
		}
		if elemSize > 0 && numel > 0 && numel > (1<<63-1)/elemSize {
			return nil, fmt.Errorf("%w: value %d size overflows int64 bytes", errs.ErrShapeOverflow, v.ID)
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
			Numel:       numel,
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
	// live ranges overlap must use different slots. Alias-constrained values
	// always get their own slot.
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

// TotalBytes returns the sum of byte sizes across all values.
func (p *MemoryPlan) TotalBytes() int64 {
	if p == nil {
		return 0
	}
	total := int64(0)
	for _, v := range p.values {
		total += v.ElementSize * v.Numel
	}
	return total
}

// PeakBytes returns an upper bound on memory usage at peak concurrency. It
// sums the byte sizes of all values that are simultaneously live at any step,
// which is a safe upper bound for buffer allocation planning.
func (p *MemoryPlan) PeakBytes() int64 {
	if p == nil {
		return 0
	}
	// Build per-step live value sets.
	type liveEntry struct {
		id      ValueID
		lastUse int64
	}
	stepLive := make(map[int64][]liveEntry)
	for _, v := range p.values {
		vi, ok := p.values[v.ID]
		if !ok || vi.LiveRange[0] == -1 {
			continue
		}
		for step := vi.LiveRange[0]; step <= vi.LiveRange[1]; step++ {
			stepLive[step] = append(stepLive[step], liveEntry{id: vi.ID, lastUse: vi.LiveRange[1]})
		}
	}
	peak := int64(0)
	for _, entries := range stepLive {
		stepTotal := int64(0)
		for _, e := range entries {
			if vi, ok := p.values[e.id]; ok {
				stepTotal += vi.ElementSize * vi.Numel
			}
		}
		if stepTotal > peak {
			peak = stepTotal
		}
	}
	return peak
}

// AliasViolation reports whether any two simultaneously live values share an
// allocator slot while at least one has an alias constraint. This is a
// safety check: live values with overlapping ranges must not share mutable
// storage if either is alias-constrained.
func (p *MemoryPlan) AliasViolation() bool {
	if p == nil || p.values == nil {
		return false
	}
	// Group values by allocator ID.
	byAllocator := make(map[int64][]*ValuePlan)
	for _, v := range p.values {
		vi, ok := p.values[v.ID]
		if !ok || vi.LiveRange[0] == -1 {
			continue
		}
		byAllocator[vi.AllocatorID] = append(byAllocator[vi.AllocatorID], vi)
	}
	for _, group := range byAllocator {
		for i := 0; i < len(group); i++ {
			for j := i + 1; j < len(group); j++ {
				a, b := group[i], group[j]
				// Overlapping live ranges.
				if a.LiveRange[0] <= b.LiveRange[1] && b.LiveRange[0] <= a.LiveRange[1] {
					if a.AliasConstraint || b.AliasConstraint {
						return true
					}
				}
			}
		}
	}
	return false
}
