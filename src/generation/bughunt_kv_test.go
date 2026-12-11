package generation

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// TestKVCacheConstructorsRejectNegativeLayers mempin bug-hunt D7:
// jumlah layer negatif tidak boleh panic makeslice.
func TestKVCacheConstructorsRejectNegativeLayers(t *testing.T) {
	cache := NewKVCache(-1)
	if cache == nil {
		t.Fatal("NewKVCache(-1) harus mengembalikan cache kosong, bukan nil/panic")
	}
	if err := cache.Close(); err != nil {
		t.Fatalf("Close cache kosong: %v", err)
	}
	if _, err := NewKVCacheWithPolicy(-1, CachePolicy{}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("NewKVCacheWithPolicy(-1): %v, want ErrInvalidArgument", err)
	}
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 4, MaxBlocks: 4}, nil)
	defer alloc.Close()
	if _, err := NewKVCacheWithBlockAllocator(-1, CachePolicy{}, alloc); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("NewKVCacheWithBlockAllocator(-1): %v, want ErrInvalidArgument", err)
	}
}
