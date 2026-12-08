package storage

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestLazyStorageMaterializesOnFirstRead(t *testing.T) {
	var calls atomic.Int32
	s, err := NewLazyStorage(8, func() ([]byte, error) {
		calls.Add(1)
		return []byte("12345678"), nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if s.Size() != 8 || calls.Load() != 0 {
		t.Fatalf("size=%d calls=%d want 8/0 (Size tidak boleh memicu materialisasi)", s.Size(), calls.Load())
	}
	if materialized, err := LazyMaterialized(s); err != nil || materialized {
		t.Fatalf("materialized=%v err=%v want false/nil sebelum read", materialized, err)
	}
	buf := make([]byte, 2)
	n, err := s.ReadAt(buf, 0)
	if err != nil || n != 2 || string(buf) != "12" {
		t.Fatalf("ReadAt n=%d err=%v buf=%q", n, err, buf)
	}
	if calls.Load() != 1 {
		t.Fatalf("calls=%d want 1 setelah read pertama", calls.Load())
	}
	buf2 := make([]byte, 8)
	if n, err := s.ReadAt(buf2, 0); err != nil || n != 8 || string(buf2) != "12345678" {
		t.Fatalf("ReadAt penuh n=%d err=%v buf=%q", n, err, buf2)
	}
	if calls.Load() != 1 {
		t.Fatalf("calls=%d want tetap 1", calls.Load())
	}
	if _, err := s.WriteAt([]byte{1}, 0); err == nil {
		t.Fatal("WriteAt pada lazy storage read-only harus error")
	}
	// Retain: handle kedua berbagi materialisasi yang sama.
	second, err := s.Retain()
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Release(); err != nil {
		t.Fatal(err)
	}
	buf3 := make([]byte, 4)
	if n, err := second.ReadAt(buf3, 4); err != nil || n != 4 || string(buf3) != "5678" {
		t.Fatalf("ReadAt retained n=%d err=%v buf=%q", n, err, buf3)
	}
	if err := second.Release(); err != nil {
		t.Fatal(err)
	}
	if _, err := second.ReadAt(buf3, 0); !errors.Is(err, errs.ErrStorageReleased) {
		t.Fatalf("ReadAt setelah release err=%v want ErrStorageReleased", err)
	}
}

func TestLazyStorageFactoryErrorIsCached(t *testing.T) {
	var calls atomic.Int32
	boom := errors.New("decode boom")
	s, err := NewLazyStorage(4, func() ([]byte, error) {
		calls.Add(1)
		return nil, boom
	})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Release()
	for i := 0; i < 2; i++ {
		if _, err := s.ReadAt(make([]byte, 4), 0); !errors.Is(err, boom) {
			t.Fatalf("read %d err=%v want boom", i, err)
		}
	}
	if calls.Load() != 1 {
		t.Fatalf("factory calls=%d want 1 (error ter-cache)", calls.Load())
	}
	if materialized, err := LazyMaterialized(s); err != nil || materialized {
		t.Fatalf("materialized=%v err=%v want false/nil setelah gagal", materialized, err)
	}
}

func TestLazyAllocatorSizeMismatch(t *testing.T) {
	allocator := LazyAllocator{Size: 8, Materialize: func() ([]byte, error) { return []byte("12345678"), nil }}
	if _, err := allocator.Allocate(context.Background(), 4); err == nil {
		t.Fatal("size tidak cocok harus ditolak")
	}
	handle, err := allocator.Allocate(context.Background(), 8)
	if err != nil {
		t.Fatal(err)
	}
	defer handle.Release()
	if materialized, _ := LazyMaterialized(handle); materialized {
		t.Fatal("Allocate tidak boleh memicu materialisasi")
	}
	heapHandle, err := NewHeapAllocator().Allocate(context.Background(), 8)
	if err != nil {
		t.Fatal(err)
	}
	defer heapHandle.Release()
	if _, err := LazyMaterialized(heapHandle); err == nil {
		t.Fatal("LazyMaterialized pada storage non-lazy harus error")
	}
}
