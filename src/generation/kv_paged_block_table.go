package generation

import (
	"context"
	"fmt"
)

// PagedKVBlockTable adalah tabel blok logis->fisik untuk KV cache.
// Ini metadata paged-block (bukan layout tensor kernel penuh).
type PagedKVBlockTable struct {
	logicalToPhysical map[int]int
	physRef           map[int]int
	nextPhysical      int
}

func NewPagedKVBlockTable() *PagedKVBlockTable {
	return &PagedKVBlockTable{logicalToPhysical: map[int]int{}, physRef: map[int]int{}}
}

func (t *PagedKVBlockTable) Map(logical, physical int) {
	if t == nil {
		return
	}
	if old, ok := t.logicalToPhysical[logical]; ok {
		t.physRef[old]--
		if t.physRef[old] <= 0 {
			delete(t.physRef, old)
		}
	}
	t.logicalToPhysical[logical] = physical
	t.physRef[physical]++
	if physical >= t.nextPhysical {
		t.nextPhysical = physical + 1
	}
}

func (t *PagedKVBlockTable) Physical(logical int) (int, bool) {
	if t == nil {
		return 0, false
	}
	p, ok := t.logicalToPhysical[logical]
	return p, ok
}

// ForkForWrite menerapkan COW: bila physical block di-share, alokasikan block fisik baru.
func (t *PagedKVBlockTable) ForkForWrite(logical int) (physical int, copied bool, err error) {
	if t == nil {
		return 0, false, fmt.Errorf("nil paged kv block table")
	}
	p, ok := t.logicalToPhysical[logical]
	if !ok {
		return 0, false, fmt.Errorf("logical block %d not mapped", logical)
	}
	if t.physRef[p] <= 1 {
		return p, false, nil
	}
	newP := t.nextPhysical
	t.nextPhysical++
	t.physRef[p]--
	t.logicalToPhysical[logical] = newP
	t.physRef[newP] = 1
	return newP, true, nil
}

func (t *PagedKVBlockTable) RefCount(physical int) int {
	if t == nil {
		return 0
	}
	return t.physRef[physical]
}

// ForkReservationForWrite menyalin reservasi bila shared (COW reservation metadata).
func (r *KVBlockReservation) ForkForWrite(ctx context.Context, bytesPerToken int64) (*KVBlockReservation, bool, error) {
	if r == nil || r.alloc == nil {
		return nil, false, fmt.Errorf("nil reservation")
	}
	r.alloc.mu.Lock()
	shared := r.refs > 1
	r.alloc.mu.Unlock()
	if !shared {
		return r, false, nil
	}
	nr, err := r.alloc.Reserve(ctx, int64(r.blocks)*r.alloc.cfg.BlockTokens, bytesPerToken)
	if err != nil {
		return nil, false, err
	}
	if err := r.Release(); err != nil {
		_ = nr.Release()
		return nil, false, err
	}
	return nr, true, nil
}
