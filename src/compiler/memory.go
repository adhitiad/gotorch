// Package compiler defines the typed graph intermediate representation (IR)
// for P7. This file implements memory planning: tracking tensor lifetimes,
// bounding concurrent memory usage, and determining when buffers can be
// reused or released.
package compiler

import (
	"fmt"
	"math"
	"sort"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// ValuePlan describes the memory plan for a single value.
type ValuePlan struct {
	ID          ValueID
	DType       dtype.DType
	Shape       []int64
	Layout      tensor.Layout
	ElementSize int64
	// Alignment adalah alignment elemen yang dibutuhkan penyimpanan value
	// ini (ukuran dtype). Slot hanya dapat dipakai ulang bila alignment
	// slotnya minimal sebesar ini.
	Alignment int64
	Numel     int64
	Bytes     int64
	// WorkspaceBytes adalah workspace kernel dari step producer value ini
	// (nol untuk input eksternal). Slot hanya dapat dipakai ulang bila
	// kapasitas workspace slotnya minimal sebesar ini.
	WorkspaceBytes int64
	Device         accelerator.Device
	Producer       NodeID
	Consumers      []NodeID
	IsOutput       bool
	RefCount       int
	AllocatorID    int64
	ReuseFrom      ValueID
	LiveRange      [2]int64 // [firstUse, lastUse] step indices
	// AliasConstraint marks values that must not be reused or overwritten by
	// compiler-owned storage while live (views, shared tensors, externally
	// owned memory). Values with a producer that set this flag keep the
	// constraint; placeholder inputs (From == nil) are always externally owned
	// and therefore never reusable by the compiler allocator.
	AliasConstraint bool
}

// MemoryPlan describes the memory layout and reuse plan for a graph.
type MemoryPlan struct {
	graphID       GraphID
	values        map[ValueID]*ValuePlan
	steps         []ExecutionStep
	maxWorkers    int
	totalBytes    int64
	peakBytes     int64
	maxAllocators int
	budgetBytes   int64
}

// NewMemoryPlanWithBudget builds a memory plan with an explicit peak-memory
// budget in bytes (zero means unlimited). When the planned peak exceeds the
// budget, planning fails with an explicit error instead of silently
// producing a plan the caller cannot allocate.
func NewMemoryPlanWithBudget(g *Graph, plan *ExecutionPlan, budgetBytes int64) (*MemoryPlan, error) {
	if budgetBytes < 0 {
		return nil, fmt.Errorf("%w: memory budget %d must not be negative", errs.ErrInvalidArgument, budgetBytes)
	}
	return newMemoryPlan(g, plan, budgetBytes)
}

// NewMemoryPlan builds a memory plan without a peak-memory budget. See
// NewMemoryPlanWithBudget for the budgeted variant.
func NewMemoryPlan(g *Graph, plan *ExecutionPlan) (*MemoryPlan, error) {
	return newMemoryPlan(g, plan, 0)
}

// NewMemoryPlan builds a memory plan from an execution plan. It assigns each
// value an allocator slot; values whose live ranges do not overlap and whose
// byte sizes fit may share the same allocator slot (buffer reuse). Values with
// alias constraints (and externally owned placeholder inputs) never share a
// slot and keep their own storage.
//
// Precondition:
//   - Graph is structurally valid (ValidateWithArity).
//   - Execution plan is built from a validated graph with the same graph ID.
//
// Postcondition:
//   - Every value with a live range has an AllocatorID >= 0.
//   - Two values with overlapping live ranges use different slots; values
//     without overlap may share a slot only when the later value fits.
//   - Values with alias constraints never share a slot with any other value.
//   - Live ranges run from producer step (first use) to the step of the last
//     consumer, so a buffer is not released before its final consumer.
//
// Postcondition on errors:
//   - An execution plan built from a different graph is rejected.
//   - Aggregate byte accounting that overflows int64 is rejected.
//   - A planned peak above a positive budgetBytes is rejected explicitly.
//
// Invariant:
//   - No tensor data is read or leaked.
func newMemoryPlan(g *Graph, plan *ExecutionPlan, budgetBytes int64) (*MemoryPlan, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	if plan == nil {
		return nil, fmt.Errorf("%w: nil plan", errs.ErrInvalidArgument)
	}
	if plan.GraphID() != g.GraphID() {
		return nil, fmt.Errorf("%w: execution plan graph %d does not match graph %d", errs.ErrInvalidArgument, plan.GraphID(), g.GraphID())
	}
	if err := g.ValidateWithArity(); err != nil {
		return nil, err
	}
	steps := plan.Steps()
	workspaceByStep := make(map[NodeID]int64, len(steps))
	for _, step := range steps {
		workspaceByStep[step.ID] = step.Metadata.WorkspaceBytes
	}

	values := make(map[ValueID]*ValuePlan, len(g.Values()))
	var valueOrder []ValueID
	for _, v := range g.Values() {
		valueOrder = append(valueOrder, v.ID)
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
		bytes := int64(0)
		if elemSize > 0 && numel > 0 {
			bytes = elemSize * numel
		}
		var producer NodeID
		if v.From != nil {
			producer = v.From.ID
		}
		values[v.ID] = &ValuePlan{
			ID:              v.ID,
			DType:           v.DType,
			Shape:           append([]int64(nil), v.Shape...),
			Layout:          v.EffectiveLayout(),
			ElementSize:     elemSize,
			Alignment:       elemSize,
			Numel:           numel,
			Bytes:           bytes,
			WorkspaceBytes:  workspaceByStep[producer],
			Device:          v.Device,
			Producer:        producer,
			Consumers:       nil,
			IsOutput:        false,
			RefCount:        0,
			AllocatorID:     -1,
			ReuseFrom:       -1,
			LiveRange:       [2]int64{-1, -1},
			AliasConstraint: v.AliasConstraint || v.From == nil,
		}
	}

	// Collect consumers and mark outputs from steps.
	producerPos := make(map[NodeID]int64, len(steps))
	for i, step := range steps {
		producerPos[step.ID] = int64(i)
		seen := make(map[ValueID]bool, len(step.Inputs))
		for _, inID := range step.Inputs {
			if seen[inID] {
				continue
			}
			seen[inID] = true
			if vi, ok := values[inID]; ok {
				vi.Consumers = append(vi.Consumers, step.ID)
				vi.RefCount++
				if vi.LiveRange[0] == -1 || int64(i) < vi.LiveRange[0] {
					vi.LiveRange[0] = int64(i)
				}
				if int64(i) > vi.LiveRange[1] {
					vi.LiveRange[1] = int64(i)
				}
			}
		}
		if step.Op == OpOutput {
			for _, inID := range step.Inputs {
				if vi, ok := values[inID]; ok {
					vi.IsOutput = true
				}
			}
		}
		for _, outID := range step.Outputs {
			if vi, ok := values[outID]; ok {
				vi.Producer = step.ID
				if vi.LiveRange[0] == -1 || int64(i) < vi.LiveRange[0] {
					vi.LiveRange[0] = int64(i)
				}
				if int64(i) > vi.LiveRange[1] {
					vi.LiveRange[1] = int64(i)
				}
			}
		}
	}
	for _, id := range valueOrder {
		vi := values[id]
		if vi.Producer != 0 && !vi.IsOutput && len(vi.Consumers) == 0 {
			vi.IsOutput = true
		}
	}

	// Resolve live ranges. Produced values are live from producer step to the
	// last consumer step; externally owned values are live from their first to
	// their last consumer step.
	for _, id := range valueOrder {
		vi := values[id]
		if vi.LiveRange[0] == -1 {
			continue
		}
		if vi.Producer != 0 {
			last := vi.LiveRange[0]
			for _, c := range vi.Consumers {
				if pos, ok := producerPos[c]; ok && pos > last {
					last = pos
				}
			}
			if len(vi.Consumers) == 0 {
				last = vi.LiveRange[0]
			}
			vi.LiveRange[1] = last
			continue
		}
		if vi.RefCount > 0 {
			first, last := int64(-1), int64(-1)
			for _, c := range vi.Consumers {
				pos, ok := producerPos[c]
				if !ok {
					continue
				}
				if first == -1 || pos < first {
					first = pos
				}
				if pos > last {
					last = pos
				}
			}
			if first != -1 {
				vi.LiveRange = [2]int64{first, last}
			}
		}
	}

	// Deterministic allocator: process values ordered by live start (then ID)
	// and reuse a freed slot when it is reusable, released before this value's
	// first use, and large enough for this value.
	order := append([]ValueID(nil), valueOrder...)
	sort.Slice(order, func(i, j int) bool {
		a, b := values[order[i]], values[order[j]]
		if a.LiveRange[0] != b.LiveRange[0] {
			return a.LiveRange[0] < b.LiveRange[0]
		}
		return order[i] < order[j]
	})
	stepIndexByID := make(map[NodeID]int, len(steps))
	for i, step := range steps {
		stepIndexByID[step.ID] = i
	}
	slots := make([]*memSlot, 0, len(order))
	for _, id := range order {
		vi := values[id]
		if vi.LiveRange[0] == -1 {
			continue
		}
		consumerIdxs := make([]int, 0, len(vi.Consumers))
		for _, cid := range vi.Consumers {
			if idx, ok := stepIndexByID[cid]; ok {
				consumerIdxs = append(consumerIdxs, idx)
			}
		}
		var reused *memSlot
		if !vi.AliasConstraint && !vi.IsOutput {
			producerIdx, hasProducer := stepIndexByID[vi.Producer]
			for _, slot := range slots {
				if !slot.reusable || slot.lastUse >= vi.LiveRange[0] || slot.capacity < vi.Bytes {
					continue
				}
				if slot.dtype != vi.DType || slot.layout != vi.Layout || slot.alignment < vi.Alignment || slot.workspace < vi.WorkspaceBytes {
					continue
				}
				if !slot.device.Equal(vi.Device) {
					continue
				}
				// Reuse wajib aman di bawah urutan dependensi, bukan hanya
				// urutan indeks plan: producer value baru harus bergantung
				// pada SETIAP consumer value lama. Memeriksa hanya
				// consumer terakhir menurut indeks tidak cukup karena
				// penjadwal paralel dapat menjalankan consumer awal
				// bersamaan dengan producer baru.
				allConsumed := hasProducer
				if hasProducer {
					for _, consumerIdx := range slot.consumers {
						if !stepDependsOn(steps, stepIndexByID, producerIdx, consumerIdx) {
							allConsumed = false
							break
						}
					}
				}
				if !allConsumed {
					continue
				}
				reused = slot
				break
			}
		}
		if reused != nil {
			assigned := reused.allocatorID
			vi.AllocatorID = assigned
			vi.ReuseFrom = reused.lastValue
			reused.lastUse = vi.LiveRange[1]
			reused.consumers = consumerIdxs
			reused.lastValue = vi.ID
			continue
		}
		assigned := int64(len(slots))
		slots = append(slots, &memSlot{
			allocatorID: assigned,
			capacity:    vi.Bytes,
			lastUse:     vi.LiveRange[1],
			consumers:   consumerIdxs,
			reusable:    !vi.AliasConstraint && !vi.IsOutput,
			lastValue:   vi.ID,
			dtype:       vi.DType,
			layout:      vi.Layout,
			device:      vi.Device,
			alignment:   vi.Alignment,
			workspace:   vi.WorkspaceBytes,
		})
		vi.AllocatorID = assigned
	}
	maxAlloc, err := computeMaxAllocators(steps, values)
	if err != nil {
		return nil, err
	}

	total := int64(0)
	for _, id := range valueOrder {
		v := values[id]
		if total > math.MaxInt64-v.Bytes {
			return nil, fmt.Errorf("%w: total byte size overflows int64", errs.ErrShapeOverflow)
		}
		total += v.Bytes
	}
	peak, err := computePeakBytes(steps, values)
	if err != nil {
		return nil, err
	}
	if budgetBytes > 0 && peak > budgetBytes {
		return nil, fmt.Errorf("%w: peak memory %d bytes exceeds budget %d bytes", errs.ErrInvalidArgument, peak, budgetBytes)
	}

	return &MemoryPlan{
		graphID:       g.GraphID(),
		values:        values,
		steps:         steps,
		maxWorkers:    plan.MaxWorkers(),
		totalBytes:    total,
		peakBytes:     peak,
		maxAllocators: int(maxAlloc),
		budgetBytes:   budgetBytes,
	}, nil
}

// BudgetBytes mengembalikan budget peak-memory plan (nol bila tak terbatas).
func (p *MemoryPlan) BudgetBytes() int64 {
	if p == nil {
		return 0
	}
	return p.budgetBytes
}

// ReleaseAfter mengembalikan step yang penyelesaiannya menandai akhir
// masa hidup value: consumer terakhirnya (atau producernya bila tak ada
// consumer). Slot value hanya boleh ditulis ulang setelah step ini selesai;
// pada eksekusi saat ini penyelesaian backend adalah kembalinya Execute.
func (p *MemoryPlan) ReleaseAfter(id ValueID) (NodeID, bool) {
	if p == nil || p.values == nil {
		return 0, false
	}
	vi, ok := p.values[id]
	if !ok || vi == nil || vi.LiveRange[0] == -1 {
		return 0, false
	}
	idx := vi.LiveRange[1]
	if idx < 0 || idx >= int64(len(p.steps)) {
		return 0, false
	}
	return p.steps[idx].ID, true
}

// computePeakBytes sums the byte sizes of simultaneously live values and
// returns the maximum over all steps. Dead values (no live range) are ignored.
func computePeakBytes(steps []ExecutionStep, values map[ValueID]*ValuePlan) (int64, error) {
	if len(steps) == 0 {
		return 0, nil
	}
	delta := make([]int64, len(steps)+1)
	for _, v := range values {
		vi := v
		if vi == nil || vi.LiveRange[0] == -1 {
			continue
		}
		if vi.LiveRange[0] >= int64(len(steps)) || vi.LiveRange[1] >= int64(len(steps)) {
			return 0, fmt.Errorf("%w: value %d live range exceeds step count", errs.ErrInvalidArgument, vi.ID)
		}
		d := vi.Bytes
		start := int(vi.LiveRange[0])
		end := int(vi.LiveRange[1])
		if delta[start] > math.MaxInt64-d {
			return 0, fmt.Errorf("%w: peak byte accounting overflows int64", errs.ErrShapeOverflow)
		}
		delta[start] += d
		if delta[end+1] < math.MinInt64+d {
			return 0, fmt.Errorf("%w: peak byte accounting overflows int64", errs.ErrShapeOverflow)
		}
		delta[end+1] -= d
	}
	current := int64(0)
	peak := int64(0)
	for i := 0; i < len(steps); i++ {
		current += delta[i]
		if current > peak {
			peak = current
		}
	}
	return peak, nil
}

// computeMaxAllocators returns the peak number of simultaneously live
// allocator slots over the execution steps.
func computeMaxAllocators(steps []ExecutionStep, values map[ValueID]*ValuePlan) (int64, error) {
	if len(steps) == 0 {
		return 0, nil
	}
	max := int64(0)
	for i := range steps {
		used := make(map[int64]bool, len(values))
		for _, v := range values {
			vi := v
			if vi == nil || vi.LiveRange[0] == -1 || int(vi.LiveRange[0]) > i || int(vi.LiveRange[1]) < i {
				continue
			}
			if vi.AllocatorID == -1 {
				return 0, fmt.Errorf("%w: value %d has no allocator slot", errs.ErrInvalidArgument, vi.ID)
			}
			used[vi.AllocatorID] = true
		}
		if count := int64(len(used)); count > max {
			max = count
		}
	}
	return max, nil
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

// MaxAllocators returns the maximum number of simultaneously live allocator slots.
func (p *MemoryPlan) MaxAllocators() int {
	if p == nil {
		return 0
	}
	return int(p.maxAllocators)
}

// TotalBytes returns the sum of byte sizes across all values.
func (p *MemoryPlan) TotalBytes() int64 {
	if p == nil {
		return 0
	}
	return p.totalBytes
}

// PeakBytes returns an upper bound on memory usage at peak concurrency. It
// sums the byte sizes of all values that are simultaneously live at any step,
// which is a safe upper bound for buffer allocation planning. A value produced
// by a step is live through its last consumer's step, never before the producer
// step.
func (p *MemoryPlan) PeakBytes() int64 {
	if p == nil {
		return 0
	}
	return p.peakBytes
}

// AliasViolation reports whether any two simultaneously live values share an
// allocator slot while at least one has an alias constraint. A shared slot is
// only legal when the values' live ranges are disjoint.
func (p *MemoryPlan) AliasViolation() bool {
	if p == nil || p.values == nil {
		return false
	}
	live := make([]*ValuePlan, 0, len(p.values))
	for _, v := range p.values {
		if v != nil && v.LiveRange[0] != -1 {
			live = append(live, v)
		}
	}
	sort.Slice(live, func(i, j int) bool {
		if live[i].LiveRange[0] != live[j].LiveRange[0] {
			return live[i].LiveRange[0] < live[j].LiveRange[0]
		}
		return live[i].ID < live[j].ID
	})
	for i := 0; i < len(live); i++ {
		a := live[i]
		for j := i + 1; j < len(live); j++ {
			b := live[j]
			if a.AllocatorID != b.AllocatorID {
				continue
			}
			overlapping := a.LiveRange[0] <= b.LiveRange[1] && b.LiveRange[0] <= a.LiveRange[1]
			if overlapping && (a.AliasConstraint || b.AliasConstraint) {
				return true
			}
		}
	}
	return false
}
