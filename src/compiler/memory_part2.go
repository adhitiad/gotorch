package compiler

import (
	"fmt"
	"math"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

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
// allocator slots over the execution steps. Sweep-line atas interval
// live-range setiap value (O(V log V)) menggantikan scan steps×values
// lama yang kuadratik pada graph besar.
func computeMaxAllocators(steps []ExecutionStep, values map[ValueID]*ValuePlan) (int64, error) {
	if len(steps) == 0 {
		return 0, nil
	}
	type allocEvent struct {
		step  int
		id    int64
		delta int
	}
	events := make([]allocEvent, 0, len(values)*2)
	for _, v := range values {
		vi := v
		if vi == nil || vi.LiveRange[0] == -1 {
			continue
		}
		start := int(vi.LiveRange[0])
		end := int(vi.LiveRange[1])
		if start < 0 || start >= len(steps) || end < start {
			continue
		}
		if vi.AllocatorID == -1 {
			return 0, fmt.Errorf("%w: value %d has no allocator slot", errs.ErrInvalidArgument, vi.ID)
		}
		if end >= len(steps) {
			end = len(steps) - 1
		}
		events = append(events, allocEvent{step: start, id: vi.AllocatorID, delta: 1})
		events = append(events, allocEvent{step: end + 1, id: vi.AllocatorID, delta: -1})
	}
	sort.Slice(events, func(i, j int) bool { return events[i].step < events[j].step })

	live := make(map[int64]int)
	distinct := 0
	max := int64(0)
	next := 0
	for i := 0; i < len(steps); i++ {
		for next < len(events) && events[next].step == i {
			event := events[next]
			next++
			before := live[event.id]
			after := before + event.delta
			live[event.id] = after
			if before == 0 && after > 0 {
				distinct++
			} else if before > 0 && after == 0 {
				distinct--
			}
		}
		if count := int64(distinct); count > max {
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
