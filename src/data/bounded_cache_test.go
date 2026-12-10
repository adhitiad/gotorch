package data

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func stringSizer() CacheSizer[string] {
	return func(value string) (int64, error) { return int64(len(value)), nil }
}

func TestBoundedMemoryCacheEntryEviction(t *testing.T) {
	cache, err := NewBoundedMemoryCache[string](CacheOptions{MaxEntries: 2}, nil)
	if err != nil {
		t.Fatalf("NewBoundedMemoryCache: %v", err)
	}
	defer cache.Close()
	ctx := context.Background()
	put := func(key, value string) {
		t.Helper()
		if err := cache.Put(ctx, key, value); err != nil {
			t.Fatalf("Put %s: %v", key, err)
		}
	}
	put("a", "1")
	put("b", "2")
	// Akses a membuatnya terbaru; b menjadi terlama dan dieviksi oleh c.
	if _, found, err := cache.Get(ctx, "a"); err != nil || !found {
		t.Fatalf("Get a = %v, %v", found, err)
	}
	put("c", "3")
	if _, found, _ := cache.Get(ctx, "b"); found {
		t.Fatal("b harus terevksi sebagai LRU")
	}
	if value, found, _ := cache.Get(ctx, "a"); !found || value != "1" {
		t.Fatalf("Get a setelah eviksi = %q, %v", value, found)
	}
	if value, found, _ := cache.Get(ctx, "c"); !found || value != "3" {
		t.Fatalf("Get c = %q, %v", value, found)
	}
	if cache.Len() != 2 {
		t.Fatalf("Len = %d, want 2", cache.Len())
	}
}

func TestBoundedMemoryCacheByteBudget(t *testing.T) {
	cache, err := NewBoundedMemoryCache[string](CacheOptions{MaxEntries: 10, MaxBytes: 10}, stringSizer())
	if err != nil {
		t.Fatalf("NewBoundedMemoryCache: %v", err)
	}
	defer cache.Close()
	ctx := context.Background()
	for key, value := range map[string]string{"a": "1234", "b": "5678"} {
		if err := cache.Put(ctx, key, value); err != nil {
			t.Fatalf("Put %s: %v", key, err)
		}
	}
	if cache.TotalBytes() != 8 {
		t.Fatalf("TotalBytes = %d, want 8", cache.TotalBytes())
	}
	// Menambah 4 byte lagi -> 12 > 10, satu entry terlama dieviksi.
	if err := cache.Put(ctx, "c", "9abc"); err != nil {
		t.Fatalf("Put c: %v", err)
	}
	if cache.TotalBytes() > 10 || cache.Len() != 2 {
		t.Fatalf("setelah eviksi bytes=%d len=%d", cache.TotalBytes(), cache.Len())
	}
	// Entry yang sendiri melebihi anggaran ditolak dan tidak disimpan.
	if err := cache.Put(ctx, "big", "0123456789X"); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Put oversize = %v, want ErrInvalidArgument", err)
	}
	if _, found, _ := cache.Get(ctx, "big"); found {
		t.Fatal("entry oversize tidak boleh tersimpan")
	}
	// Update entry yang ada menyesuaikan total byte.
	if err := cache.Put(ctx, "c", "z"); err != nil {
		t.Fatalf("Put update c: %v", err)
	}
	if got := cache.TotalBytes(); got > 10 {
		t.Fatalf("TotalBytes setelah update = %d", got)
	}
}

func TestBoundedMemoryCacheTTL(t *testing.T) {
	now := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)
	cache, err := NewBoundedMemoryCache[string](CacheOptions{
		MaxEntries: 4,
		TTL:        time.Minute,
		Now:        func() time.Time { return now },
	}, nil)
	if err != nil {
		t.Fatalf("NewBoundedMemoryCache: %v", err)
	}
	defer cache.Close()
	ctx := context.Background()
	if err := cache.Put(ctx, "k", "v"); err != nil {
		t.Fatalf("Put: %v", err)
	}
	if _, found, _ := cache.Get(ctx, "k"); !found {
		t.Fatal("entry hidup harus hit sebelum TTL")
	}
	now = now.Add(61 * time.Second)
	if _, found, _ := cache.Get(ctx, "k"); found {
		t.Fatal("entry kedaluwarsa harus miss")
	}
	if cache.Len() != 0 {
		t.Fatalf("Len setelah kedaluwarsa = %d, want 0", cache.Len())
	}
}

func TestBoundedMemoryCacheValidationAndClose(t *testing.T) {
	if _, err := NewBoundedMemoryCache[string](CacheOptions{}, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("MaxEntries 0 = %v, want ErrInvalidArgument", err)
	}
	if _, err := NewBoundedMemoryCache[string](CacheOptions{MaxEntries: 1, MaxBytes: 100}, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("MaxBytes tanpa sizer = %v, want ErrInvalidArgument", err)
	}
	if _, err := NewBoundedMemoryCache[string](CacheOptions{MaxEntries: 1, TTL: -time.Second}, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("TTL negatif = %v, want ErrInvalidArgument", err)
	}
	cache, err := NewBoundedMemoryCache[string](CacheOptions{MaxEntries: 2}, nil)
	if err != nil {
		t.Fatalf("NewBoundedMemoryCache: %v", err)
	}
	ctx := context.Background()
	if err := cache.Put(ctx, "a", "1"); err != nil {
		t.Fatalf("Put: %v", err)
	}
	if err := cache.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := cache.Close(); err != nil {
		t.Fatalf("Close kedua harus idempoten: %v", err)
	}
	if _, _, err := cache.Get(ctx, "a"); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Get setelah Close = %v, want ErrInvalidState", err)
	}
	if err := cache.Put(ctx, "b", "2"); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Put setelah Close = %v, want ErrInvalidState", err)
	}
}

func TestBoundedMemoryCacheConcurrentAccess(t *testing.T) {
	cache, err := NewBoundedMemoryCache[string](CacheOptions{MaxEntries: 32, MaxBytes: 4096}, stringSizer())
	if err != nil {
		t.Fatalf("NewBoundedMemoryCache: %v", err)
	}
	defer cache.Close()
	ctx := context.Background()
	var wg sync.WaitGroup
	for worker := 0; worker < 8; worker++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				key := fmt.Sprintf("k-%d-%d", worker, i%8)
				if err := cache.Put(ctx, key, "value-value"); err != nil {
					t.Errorf("Put %s: %v", key, err)
					return
				}
				_, _, _ = cache.Get(ctx, key)
			}
		}(worker)
	}
	wg.Wait()
	if cache.Len() > 32 || cache.TotalBytes() > 4096 {
		t.Fatalf("batas terlampaui: len=%d bytes=%d", cache.Len(), cache.TotalBytes())
	}
}

// TestBoundedMemoryCacheZeroValueNoPanic membuktikan zero value (tanpa
// konstruktor) tidak panic pada pemanggilan now() nil / order nil:
// Put menolak dengan ErrInvalidState, Len/TotalBytes/Get/Delete aman,
// dan Close idempoten.
func TestBoundedMemoryCacheZeroValueNoPanic(t *testing.T) {
	var cache BoundedMemoryCache[string]
	ctx := context.Background()
	if err := cache.Put(ctx, "k", "v"); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("zero-value Put err=%v, want ErrInvalidState", err)
	}
	if _, ok, err := cache.Get(ctx, "k"); err != nil || ok {
		t.Fatalf("zero-value Get=(ok=%v, err=%v), want miss tanpa error", ok, err)
	}
	if err := cache.Delete(ctx, "k"); err != nil {
		t.Fatalf("zero-value Delete err=%v, want nil", err)
	}
	if cache.Len() != 0 || cache.TotalBytes() != 0 {
		t.Fatalf("zero-value Len/TotalBytes=%d/%d, want 0/0", cache.Len(), cache.TotalBytes())
	}
	if err := cache.Close(); err != nil {
		t.Fatalf("zero-value Close err=%v, want nil", err)
	}
	if err := cache.Close(); err != nil {
		t.Fatalf("second zero-value Close err=%v, want nil", err)
	}
}
