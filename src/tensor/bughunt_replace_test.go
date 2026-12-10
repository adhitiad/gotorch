package tensor

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/storage"
)

// Bug hunt: ReplaceStorage untuk tensor strided harus memvalidasi
// rentang byte strided penuh (RequiredBytes), bukan ukuran packed —
// storage 8 byte tidak cukup untuk slice [2] stride-2 float32 (butuh 12).
func TestBughuntReplaceStorageStridedSpan(t *testing.T) {
	base, err := From([]float32{1, 2, 3, 4}, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer base.Close()
	sliced, err := base.Slice(0, 0, 4, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer sliced.Close()

	small, err := storage.NewHeapAllocator().Allocate(context.Background(), 8)
	if err != nil {
		t.Fatal(err)
	}
	defer small.Release()
	if err := sliced.ReplaceStorage(small); err == nil {
		t.Fatal("undersized replacement storage for strided tensor accepted, want error")
	}

	enough, err := storage.NewHeapAllocator().Allocate(context.Background(), 12)
	if err != nil {
		t.Fatal(err)
	}
	defer enough.Release()
	if err := sliced.ReplaceStorage(enough); err != nil {
		t.Fatalf("adequate replacement storage rejected: %v", err)
	}
}
