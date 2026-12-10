package memory

import (
	"context"
	"testing"
)

// Bug hunt: OnEvict dipanggil dengan mu terpegang; callback yang
// melepaskan reservasi (atau memanggil metode Budget lain) deadlock.
// Reserve harus memanggil OnEvict tanpa memegang mu. Test ini hang
// pada implementasi lama (jalankan dengan -timeout saat reproduksi).
func TestBughuntPressureEvictCallbackReleasesReservation(t *testing.T) {
	ctx := context.Background()
	var idle *Reservation
	budget, err := NewBudget(BudgetConfig{
		Limits: BudgetLimits{HeapBytes: 100},
		Policy: PressureEvict,
		OnEvict: func(category MemoryCategory, need int64) (int64, error) {
			if idle != nil {
				if err := idle.Release(); err != nil {
					return 0, err
				}
				idle = nil
			}
			return 80, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	idle, err = budget.Reserve(ctx, MemoryHeap, 80)
	if err != nil {
		t.Fatal(err)
	}
	second, err := budget.Reserve(ctx, MemoryHeap, 60)
	if err != nil {
		t.Fatalf("reserve after eviction: %v", err)
	}
	defer second.Release()
	stats := budget.Stats()
	if stats.Usage.HeapBytes != 60 {
		t.Fatalf("usage=%d, want 60 (only second reservation live)", stats.Usage.HeapBytes)
	}
}
