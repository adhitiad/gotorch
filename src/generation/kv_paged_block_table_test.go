package generation

import (
	"context"
	"testing"
)

func TestPagedKVBlockTableCOW(t *testing.T) {
	tab := NewPagedKVBlockTable()
	tab.Map(0, 10)
	tab.Map(1, 10) // share physical
	if tab.RefCount(10) != 2 {
		t.Fatalf("ref=%d", tab.RefCount(10))
	}
	p, copied, err := tab.ForkForWrite(1)
	if err != nil {
		t.Fatal(err)
	}
	if !copied || p == 10 {
		t.Fatalf("copied=%v p=%d", copied, p)
	}
	if tab.RefCount(10) != 1 {
		t.Fatalf("old ref=%d", tab.RefCount(10))
	}
	p2, copied2, err := tab.ForkForWrite(0)
	if err != nil {
		t.Fatal(err)
	}
	if copied2 || p2 != 10 {
		t.Fatalf("unique should not copy: copied=%v p=%d", copied2, p2)
	}
}

func TestKVBlockReservationForkForWrite(t *testing.T) {
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 16, MaxBlocks: 8}, nil)
	r, err := alloc.Reserve(context.Background(), 16, 8)
	if err != nil {
		t.Fatal(err)
	}
	r.AddRef()
	nr, copied, err := r.ForkForWrite(context.Background(), 8)
	if err != nil {
		t.Fatal(err)
	}
	if !copied || nr == nil || nr == r {
		t.Fatalf("expected copy")
	}
	_ = nr.Release()
	_ = r.Release()
}
