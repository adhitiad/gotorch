package storage

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// TestHeapAllocateRejectsOversize mempin bug-hunt B1: ukuran yang
// lolos pemeriksaan int64 tetapi melebihi batas alokasi bersama
// harus menghasilkan error, bukan panic makeslice.
func TestHeapAllocateRejectsOversize(t *testing.T) {
	allocator := NewHeapAllocator()
	for _, size := range []int64{MaxAllocationBytes + 1, int64(1) << 45, int64(1) << 62} {
		if _, err := allocator.Allocate(context.Background(), size); !errors.Is(err, errs.ErrShapeOverflow) {
			t.Fatalf("size %d: err=%v, want ErrShapeOverflow", size, err)
		}
	}
	// Batas itu sendiri masih diterima konstruksinya tidak diuji di
	// sini (alokasi 32 GiB nyata tidak layak di CI); yang dipin
	// adalah penolakan di atas batas tanpa panic.
}
