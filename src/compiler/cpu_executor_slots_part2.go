package compiler

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// producerDependsOnAllConsumers memeriksa prasyarat dependensi lease:
// producer stepID harus bergantung transitif pada setiap step consumer dari
// previous. Memanggilnya dengan slotMu terpegang.
func (e *CPUExecutor) producerDependsOnAllConsumers(producer NodeID, previous ValueID) bool {
	mp := e.memPlan
	if mp == nil {
		return false
	}
	producerIdx, ok := e.stepIndexByID[producer]
	if !ok {
		return false
	}
	prev, ok := mp.values[previous]
	if !ok || prev == nil {
		return false
	}
	// Tanpa consumer, previous adalah output graph menurut konstruksi
	// MemoryPlan dan slotnya tidak pernah reusable; lease ditolak aman.
	if len(prev.Consumers) == 0 {
		return false
	}
	for _, consumerID := range prev.Consumers {
		consumerIdx, ok := e.stepIndexByID[consumerID]
		if !ok {
			return false
		}
		if !stepDependsOn(mp.steps, e.stepIndexByID, producerIdx, consumerIdx) {
			return false
		}
	}
	return true
}

// noteStepConsumed memperbarui pembukuan lease setelah satu step berhasil:
// setiap input unik yang sedang disewa kehilangan satu sisa consumer, dan
// slotnya bebas bila habis. Aman dipanggil konkuren dari RunParallel.
func (e *CPUExecutor) noteStepConsumed(step *ExecutionStep) {
	if e == nil || step == nil || len(step.Inputs) == 0 {
		return
	}
	e.slotMu.Lock()
	defer e.slotMu.Unlock()
	if e.memPlan == nil {
		return
	}
	for i, inID := range step.Inputs {
		// Dedup tanpa alokasi: input per step sedikit, scan prefix cukup.
		duplicate := false
		for _, prev := range step.Inputs[:i] {
			if prev == inID {
				duplicate = true
				break
			}
		}
		if duplicate {
			continue
		}
		if _, leased := e.remaining[inID]; !leased {
			continue
		}
		e.remaining[inID]--
		if e.remaining[inID] > 0 {
			continue
		}
		delete(e.remaining, inID)
		// Slot berasal dari MemoryPlan (satu-satunya sumber kebenaran
		// penempatan); tidak perlu map leased terpisah. Lease template
		// dikembalikan ke pool agar executor/run lain dapat memakainya.
		if vp, ok := e.memPlan.values[inID]; ok && vp != nil {
			if buf, ok := e.slots[vp.AllocatorID]; ok && buf != nil && buf.lastValue == inID {
				buf.busy = false
				if e.slotPool != nil {
					e.slotPool.release(buf.key, slotLeaseToken{executor: e, slot: vp.AllocatorID, value: inID, valid: true})
				}
				delete(e.heldTemplates, buf.key)
			}
		}
	}
}

// releaseSlotTemplates melepas lease pool executor ini: pool milik sendiri
// ditutup penuh, pool bersama hanya melepaskan kepemilikan lease (template
// tetap hidup untuk run berikutnya). Handle yang sudah diserahkan tetap
// hidup lewat retain masing-masing. Dipakai Close; aman dipanggil berulang.
func (e *CPUExecutor) releaseSlotTemplates() {
	if e == nil {
		return
	}
	e.slotMu.Lock()
	defer e.slotMu.Unlock()
	e.detachSlotPoolLocked(false)
	for id := range e.slots {
		delete(e.slots, id)
	}
	e.remaining = nil
}

// allocDispatchOutput mengalokasikan tensor output untuk dispatch compute:
// lease slot bila memenuhi syarat, selain itu alokasi segar persis seperti
// perilaku sebelum reuse.
func (e *CPUExecutor) allocDispatchOutput(step *ExecutionStep) (*tensor.Tensor, error) {
	if len(step.Outputs) == 0 {
		return nil, fmt.Errorf("%w: step %d has no outputs", errs.ErrInvalidArgument, step.ID)
	}
	if leased, ok := e.leaseOutput(step, step.Outputs[0]); ok {
		return leased, nil
	}
	return e.allocLike(step.Outputs[0])
}
