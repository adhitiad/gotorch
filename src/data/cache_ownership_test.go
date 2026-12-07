package data

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

type fakeCloser struct {
	closes atomic.Int32
	err    error
}

func (f *fakeCloser) Close() error {
	f.closes.Add(1)
	return f.err
}

func TestCloseSampleValues(t *testing.T) {
	shared := &fakeCloser{}
	boom := errors.New("close boom")
	failing := &fakeCloser{err: boom}
	tensorValue, err := tensor.From([]float64{1}, 1)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	sample := sampleWithFields(t, map[string]any{
		"a":      shared,
		"same":   shared,
		"fail":   failing,
		"tensor": tensorValue,
		"text":   "bukan closer",
	})
	err = CloseSampleValues(sample)
	if !errors.Is(err, boom) {
		t.Fatalf("CloseSampleValues error = %v, want membungkus error closer", err)
	}
	if got := shared.closes.Load(); got != 1 {
		t.Fatalf("closer bersama ditutup %d kali, want tepat 1 (dedupe)", got)
	}
	if got := failing.closes.Load(); got != 1 {
		t.Fatalf("closer gagal ditutup %d kali, want 1", got)
	}
	if _, readErr := tensor.Read[float64](tensorValue); readErr == nil {
		t.Fatal("tensor harus sudah tertutup oleh CloseSampleValues")
	}

	plain := sampleWithFields(t, map[string]any{"x": "teks"})
	if err := CloseSampleValues(plain); err != nil {
		t.Fatalf("CloseSampleValues tanpa closer = %v, want nil", err)
	}
	if err := CloseSampleValues(Sample{}); err != nil {
		t.Fatalf("CloseSampleValues sampel kosong = %v, want nil", err)
	}
}

func TestBoundedMemoryCacheCloseEvictedValues(t *testing.T) {
	ctx := context.Background()
	cache, err := NewBoundedMemoryCache[*fakeCloser](CacheOptions{MaxEntries: 2, CloseEvictedValues: true}, nil)
	if err != nil {
		t.Fatalf("NewBoundedMemoryCache: %v", err)
	}
	a := &fakeCloser{}
	b := &fakeCloser{}
	c := &fakeCloser{}
	a2 := &fakeCloser{}
	for key, value := range map[string]*fakeCloser{"a": a, "b": b} {
		if err := cache.Put(ctx, key, value); err != nil {
			t.Fatalf("Put %s: %v", key, err)
		}
	}
	if _, found, _ := cache.Get(ctx, "a"); !found {
		t.Fatal("a harus hit sebelum eviksi")
	}
	if err := cache.Put(ctx, "c", c); err != nil {
		t.Fatalf("Put c: %v", err)
	}
	if got := b.closes.Load(); got != 1 {
		t.Fatalf("nilai terevksi b ditutup %d kali, want 1", got)
	}
	if a.closes.Load() != 0 || c.closes.Load() != 0 {
		t.Fatalf("nilai yang masih di cache tidak boleh ditutup: a=%d c=%d", a.closes.Load(), c.closes.Load())
	}
	// Replacement menutup nilai lama.
	if err := cache.Put(ctx, "a", a2); err != nil {
		t.Fatalf("Put replacement: %v", err)
	}
	if got := a.closes.Load(); got != 1 {
		t.Fatalf("nilai lama a ditutup %d kali setelah replacement, want 1", got)
	}
	// Delete menutup nilai.
	if err := cache.Delete(ctx, "c"); err != nil {
		t.Fatalf("Delete c: %v", err)
	}
	if got := c.closes.Load(); got != 1 {
		t.Fatalf("nilai ter-delete c ditutup %d kali, want 1", got)
	}
	// Close menutup sisa dan idempoten.
	if err := cache.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if got := a2.closes.Load(); got != 1 {
		t.Fatalf("nilai sisa a2 ditutup %d kali oleh Close, want 1", got)
	}
	if err := cache.Close(); err != nil {
		t.Fatalf("Close kedua: %v", err)
	}
	if a2.closes.Load() != 1 {
		t.Fatalf("Close kedua menutup lagi: %d", a2.closes.Load())
	}
}

func TestBoundedMemoryCacheEvictionDoesNotCloseByDefault(t *testing.T) {
	ctx := context.Background()
	cache, err := NewBoundedMemoryCache[*fakeCloser](CacheOptions{MaxEntries: 1}, nil)
	if err != nil {
		t.Fatalf("NewBoundedMemoryCache: %v", err)
	}
	first := &fakeCloser{}
	second := &fakeCloser{}
	if err := cache.Put(ctx, "a", first); err != nil {
		t.Fatalf("Put a: %v", err)
	}
	if err := cache.Put(ctx, "b", second); err != nil {
		t.Fatalf("Put b: %v", err)
	}
	if err := cache.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if first.closes.Load() != 0 || second.closes.Load() != 0 {
		t.Fatalf("default tanpa opsi tidak boleh menutup nilai: first=%d second=%d", first.closes.Load(), second.closes.Load())
	}
}

func TestBoundedMemoryCacheEvictionCloseErrorPropagates(t *testing.T) {
	boom := errors.New("evict close boom")
	cache, err := NewBoundedMemoryCache[*fakeCloser](CacheOptions{MaxEntries: 1, CloseEvictedValues: true}, nil)
	if err != nil {
		t.Fatalf("NewBoundedMemoryCache: %v", err)
	}
	defer cache.Close()
	ctx := context.Background()
	failing := &fakeCloser{err: boom}
	if err := cache.Put(ctx, "a", failing); err != nil {
		t.Fatalf("Put a: %v", err)
	}
	if err := cache.Put(ctx, "b", &fakeCloser{}); !errors.Is(err, boom) {
		t.Fatalf("Put yang mengevksi closer gagal = %v, want error close terevksi", err)
	}
	if _, found, _ := cache.Get(ctx, "b"); !found {
		t.Fatal("entry baru harus tetap tersimpan meski close eviksi gagal")
	}
}
