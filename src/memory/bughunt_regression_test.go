package memory

import (
	"context"
	"testing"
)

// Callback OnEvict yang me-release reservasi idle sudah mengurangi
// usage lewat Release; byte yang dikembalikan callback tidak boleh
// dikurangkan lagi dari usage (accounting ganda mengecilkan Usage
// dan membiarkan limit ditembus reservasi berikutnya).
func TestBughuntEvictCallbackReleaseNotDoubleCounted(t *testing.T) {
	ctx := context.Background()
	var idle *Reservation
	released := false
	budget, err := NewBudget(BudgetConfig{
		Limits: BudgetLimits{HeapBytes: 1000},
		Policy: PressureEvict,
		OnEvict: func(category MemoryCategory, need int64) (int64, error) {
			if released || idle == nil {
				return 0, nil
			}
			released = true
			// Byte yang benar-benar dibebaskan ditangkap sebelum
			// Release (Bytes() sesudah Release bernilai 0).
			freed := idle.Bytes()
			if err := idle.Release(); err != nil {
				return 0, err
			}
			return freed, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	live, err := budget.Reserve(ctx, MemoryHeap, 200)
	if err != nil {
		t.Fatal(err)
	}
	defer live.Release()
	idle, err = budget.Reserve(ctx, MemoryHeap, 80)
	if err != nil {
		t.Fatal(err)
	}

	big, err := budget.Reserve(ctx, MemoryHeap, 800)
	if err != nil {
		t.Fatalf("reservasi besar sesudah eviction-release: %v", err)
	}
	defer big.Release()

	if got := budget.Stats().Usage.HeapBytes; got != 1000 {
		t.Fatalf("Usage.HeapBytes=%d, want 1000 (200 live + 800; 80 idle sudah terlepas lewat Release)", got)
	}
}
