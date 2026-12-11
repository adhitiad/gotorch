package storage

import (
	"context"
	"testing"
)

// TestHeapDirectBytesLifecycle membuktikan kontrak DirectAccess pada heap
// storage: slice pinjaman menunjuk data yang sama, handle lain yang dilepas
// tidak mematikan pinjaman selama satu handle masih hidup, dan pinjaman
// ditolak setelah semua handle dilepas.
func TestHeapDirectBytesLifecycle(t *testing.T) {
	handle, err := NewHeapAllocator().Allocate(context.Background(), 16)
	if err != nil {
		t.Fatalf("Allocate: %v", err)
	}
	direct, ok := handle.(DirectAccess)
	if !ok {
		t.Fatalf("heap storage harus mengimplementasikan DirectAccess")
	}
	data, ok := direct.DirectBytes()
	if !ok || len(data) != 16 {
		t.Fatalf("DirectBytes=(len=%d, ok=%v), want (16, true)", len(data), ok)
	}
	if _, err := handle.WriteAt([]byte{1, 2, 3, 4}, 0); err != nil {
		t.Fatalf("WriteAt: %v", err)
	}
	if data[0] != 1 || data[3] != 4 {
		t.Fatalf("slice pinjaman tidak menunjuk data yang sama: %v", data[:4])
	}

	retained, err := handle.Retain()
	if err != nil {
		t.Fatalf("Retain: %v", err)
	}
	if err := handle.Release(); err != nil {
		t.Fatalf("Release: %v", err)
	}
	retainedDirect, ok := retained.(DirectAccess)
	if !ok {
		t.Fatalf("handle retain harus mengimplementasikan DirectAccess")
	}
	if _, ok := retainedDirect.DirectBytes(); !ok {
		t.Fatalf("DirectBytes setelah handle lain dilepas harus tetap ok (retain hidup)")
	}
	if err := retained.Release(); err != nil {
		t.Fatalf("Release retained: %v", err)
	}
	if _, ok := retainedDirect.DirectBytes(); ok {
		t.Fatalf("DirectBytes setelah semua handle dilepas harus ok=false")
	}
}

// TestHeapDirectBytesReleasedHandle membuktikan handle yang sudah dilepas
// sendiri menolak pinjaman langsung.
func TestHeapDirectBytesReleasedHandle(t *testing.T) {
	handle, err := NewHeapAllocator().Allocate(context.Background(), 8)
	if err != nil {
		t.Fatalf("Allocate: %v", err)
	}
	if err := handle.Release(); err != nil {
		t.Fatalf("Release: %v", err)
	}
	direct := handle.(DirectAccess)
	if data, ok := direct.DirectBytes(); ok || data != nil {
		t.Fatalf("DirectBytes handle terlepas=(%v, %v), want (nil, false)", data, ok)
	}
}
