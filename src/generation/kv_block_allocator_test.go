package generation

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/memory"
)

func TestKVBlockAllocatorBudgetAndSharing(t *testing.T) {
	budget, err := memory.NewBudget(memory.BudgetConfig{Limits: memory.BudgetLimits{KVCacheBytes: 1024}})
	if err != nil {
		t.Fatal(err)
	}
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 16, MaxBlocks: 4}, budget)
	r, err := alloc.Reserve(context.Background(), 16, 8) // 1 block, 128 bytes
	if err != nil {
		t.Fatal(err)
	}
	if r.Blocks() != 1 || r.Bytes() != 128 {
		t.Fatalf("blocks=%d bytes=%d", r.Blocks(), r.Bytes())
	}
	r.AddRef() // sharing
	if err := r.Release(); err != nil {
		t.Fatal(err)
	}
	used, _ := alloc.Stats()
	if used != 1 {
		t.Fatalf("used after shared release=%d", used)
	}
	if err := r.Release(); err != nil {
		t.Fatal(err)
	}
	used, _ = alloc.Stats()
	if used != 0 {
		t.Fatalf("used after final release=%d", used)
	}
}

func TestKVBlockAllocatorLimit(t *testing.T) {
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 16, MaxBlocks: 1}, nil)
	_, err := alloc.Reserve(context.Background(), 32, 8)
	if err == nil {
		t.Fatal("expected block limit error")
	}
}
