package compiler

import (
	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// memSlot is a compiler allocator slot. A slot may be reused only when its
// previous value is no longer live in dependency order (last consumer is a
// transitive ancestor of the new value's producer, which is stronger than
// plan-index order and therefore also safe under parallel scheduling), the
// slot capacity covers the new value, and dtype, layout, device, alignment,
// and workspace requirements are all compatible. Alias-constrained and
// graph-output values never have their slots reused.
type memSlot struct {
	allocatorID int64
	capacity    int64
	lastUse     int64
	// consumers adalah indeks step semua consumer value terakhir slot
	// ini. Reuse hanya aman bila producer value baru bergantung pada
	// SETIAP consumer tersebut (bukan hanya yang terakhir menurut
	// indeks plan), karena penjadwalan paralel dapat menjalankan
	// consumer mana pun bersamaan dengan producer baru.
	consumers []int
	reusable  bool
	lastValue ValueID
	dtype     dtype.DType
	layout    tensor.Layout
	device    accelerator.Device
	alignment int64
	workspace int64
}

// stepDependsOn melaporkan apakah step fromIdx secara transitif bergantung
// pada step targetIdx melalui edge Dependencies plan.
func stepDependsOn(steps []ExecutionStep, indexByID map[NodeID]int, fromIdx, targetIdx int) bool {
	if fromIdx == targetIdx {
		return true
	}
	visited := make([]bool, len(steps))
	stack := []int{fromIdx}
	visited[fromIdx] = true
	for len(stack) > 0 {
		cur := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		for _, depID := range steps[cur].Dependencies {
			depIdx, ok := indexByID[depID]
			if !ok {
				continue
			}
			if depIdx == targetIdx {
				return true
			}
			if !visited[depIdx] {
				visited[depIdx] = true
				stack = append(stack, depIdx)
			}
		}
	}
	return false
}
