package memory

import (
	"context"
	"errors"
	"testing"
	"time"
)

func TestBudgetReserveReleaseAndStats(t *testing.T) {
	b, err := NewBudget(BudgetConfig{Limits: BudgetLimits{HeapBytes: 100, MappedVirtualBytes: 200}})
	if err != nil {
		t.Fatal(err)
	}
	r, err := b.Reserve(context.Background(), MemoryHeap, 40)
	if err != nil {
		t.Fatalf("Reserve: %v", err)
	}
	s := b.Stats()
	if s.Usage.HeapBytes != 40 || s.HighWater.HeapBytes != 40 || s.Reservations != 1 {
		t.Fatalf("stats=%+v", s)
	}
	if err := r.Release(); err != nil {
		t.Fatalf("Release: %v", err)
	}
	s = b.Stats()
	if s.Usage.HeapBytes != 0 || s.Releases != 1 {
		t.Fatalf("stats after release=%+v", s)
	}
	if err := r.Release(); err == nil {
		t.Fatal("expected double release error")
	}
}

func TestBudgetLimitAndEvictionCallback(t *testing.T) {
	b, err := NewBudget(BudgetConfig{Limits: BudgetLimits{CacheBytes: 10}, Policy: PressureReject})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := b.Reserve(context.Background(), MemoryCache, 11); err == nil {
		t.Fatal("expected limit error")
	}

	evicted := false
	b2, err := NewBudget(BudgetConfig{
		Limits: BudgetLimits{CacheBytes: 10},
		Policy: PressureEvict,
		OnEvict: func(cat MemoryCategory, need int64) (int64, error) {
			evicted = true
			if cat != MemoryCache || need != 2 {
				t.Fatalf("unexpected evict cat=%s need=%d", cat, need)
			}
			return need, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	r1, err := b2.Reserve(context.Background(), MemoryCache, 8)
	if err != nil {
		t.Fatal(err)
	}
	r2, err := b2.Reserve(context.Background(), MemoryCache, 4)
	if err != nil {
		t.Fatalf("Reserve with evict: %v", err)
	}
	st := b2.Stats()
	if !evicted || st.Evictions != 1 || st.Usage.CacheBytes != 10 {
		t.Fatalf("stats=%+v evicted=%v", st, evicted)
	}
	if err := r2.Release(); err != nil {
		t.Fatalf("release r2: %v", err)
	}
	// r1 masih mewakili reservasi lama; pelepasan setelah eviction callback
	// akan underflow secara akuntansi dan harus error.
	if err := r1.Release(); err == nil {
		t.Fatal("expected stale reservation release error")
	}
}

func TestBudgetRejectsInvalidInputAndCanceledContext(t *testing.T) {
	b, _ := NewBudget(BudgetConfig{})
	if _, err := b.Reserve(context.Background(), MemoryHeap, -1); err == nil {
		t.Fatal("expected negative bytes error")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := b.Reserve(ctx, MemoryHeap, 1); err == nil {
		t.Fatal("expected canceled error")
	}
}

func waitForWaiting(t *testing.T, b *Budget, want int) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if b.Stats().Waiting >= want {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("waiting=%d want >= %d", b.Stats().Waiting, want)
}

func TestBudgetQueueWaitsForRelease(t *testing.T) {
	b, err := NewBudget(BudgetConfig{Limits: BudgetLimits{HeapBytes: 100}, Policy: PressureQueue})
	if err != nil {
		t.Fatal(err)
	}
	hold, err := b.Reserve(context.Background(), MemoryHeap, 100)
	if err != nil {
		t.Fatal(err)
	}
	type result struct {
		res *Reservation
		err error
	}
	done := make(chan result, 1)
	go func() {
		res, err := b.Reserve(context.Background(), MemoryHeap, 60)
		done <- result{res, err}
	}()
	waitForWaiting(t, b, 1)
	select {
	case r := <-done:
		t.Fatalf("queue Reserve returned early: %+v", r)
	case <-time.After(50 * time.Millisecond):
	}
	if err := hold.Release(); err != nil {
		t.Fatal(err)
	}
	select {
	case r := <-done:
		if r.err != nil {
			t.Fatalf("queued Reserve: %v", r.err)
		}
		if r.res.Bytes() != 60 {
			t.Fatalf("granted=%d want 60", r.res.Bytes())
		}
		if used := b.Stats().Usage.HeapBytes; used != 60 {
			t.Fatalf("usage=%d want 60", used)
		}
		if err := r.res.Release(); err != nil {
			t.Fatal(err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("queued Reserve did not complete after release")
	}
	if b.Stats().Waiting != 0 {
		t.Fatalf("waiting=%d want 0", b.Stats().Waiting)
	}
}

func TestBudgetQueueHeadOfLineAndCancel(t *testing.T) {
	b, err := NewBudget(BudgetConfig{Limits: BudgetLimits{WorkspaceBytes: 100}, Policy: PressureQueue})
	if err != nil {
		t.Fatal(err)
	}
	hold, err := b.Reserve(context.Background(), MemoryWorkspace, 90)
	if err != nil {
		t.Fatal(err)
	}
	defer hold.Release()

	ctxA, cancelA := context.WithCancel(context.Background())
	doneA := make(chan error, 1)
	go func() {
		_, err := b.Reserve(ctxA, MemoryWorkspace, 50)
		doneA <- err
	}()
	waitForWaiting(t, b, 1)

	type result struct {
		res *Reservation
		err error
	}
	doneB := make(chan result, 1)
	go func() {
		res, err := b.Reserve(context.Background(), MemoryWorkspace, 10)
		doneB <- result{res, err}
	}()
	waitForWaiting(t, b, 2)
	// B (10 byte) sebenarnya muat di sisa 10 byte, tetapi antrean FIFO
	// per kategori menahannya di belakang A (50 byte).
	select {
	case r := <-doneB:
		t.Fatalf("B returned behind head-of-line waiter: %+v", r)
	case <-time.After(50 * time.Millisecond):
	}

	cancelA()
	select {
	case err := <-doneA:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("A err=%v want context.Canceled", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("A did not cancel")
	}
	// B menjadi kepala antrean dan langsung muat tanpa release tambahan.
	select {
	case r := <-doneB:
		if r.err != nil {
			t.Fatalf("B Reserve: %v", r.err)
		}
		if err := r.res.Release(); err != nil {
			t.Fatal(err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("B did not complete after A cancelled")
	}
}

func TestBudgetQueueOversizedFailsImmediately(t *testing.T) {
	b, err := NewBudget(BudgetConfig{Limits: BudgetLimits{HeapBytes: 100}, Policy: PressureQueue})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()
	if _, err := b.Reserve(ctx, MemoryHeap, 150); !errors.Is(err, ErrMemoryLimit) {
		t.Fatalf("oversized Reserve err=%v want ErrMemoryLimit", err)
	}
	if b.Stats().Waiting != 0 {
		t.Fatalf("waiting=%d want 0", b.Stats().Waiting)
	}
}

func TestBudgetQueueMaxWaiters(t *testing.T) {
	b, err := NewBudget(BudgetConfig{Limits: BudgetLimits{HeapBytes: 10}, Policy: PressureQueue, MaxWaiters: 1})
	if err != nil {
		t.Fatal(err)
	}
	hold, err := b.Reserve(context.Background(), MemoryHeap, 10)
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() {
		res, err := b.Reserve(context.Background(), MemoryHeap, 10)
		if err == nil {
			_ = res.Release()
		}
		done <- err
	}()
	waitForWaiting(t, b, 1)
	// Antrean sudah penuh (1 waiter): Reserve kedua harus gagal seketika,
	// tidak mengantre tanpa batas.
	if _, err := b.Reserve(context.Background(), MemoryHeap, 1); !errors.Is(err, ErrMemoryLimit) {
		t.Fatalf("second queued Reserve err=%v want ErrMemoryLimit", err)
	}
	if err := hold.Release(); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("queued waiter: %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("queued waiter did not complete after release")
	}
}

func TestBudgetBoundedPartialGrantAndGrow(t *testing.T) {
	b, err := NewBudget(BudgetConfig{Limits: BudgetLimits{HeapBytes: 100}, Policy: PressureBound})
	if err != nil {
		t.Fatal(err)
	}
	r, err := b.Reserve(context.Background(), MemoryHeap, 150)
	if err != nil {
		t.Fatalf("bounded Reserve: %v", err)
	}
	if r.Bytes() != 100 || r.Requested() != 150 || r.Satisfied() {
		t.Fatalf("partial grant bytes=%d requested=%d satisfied=%v want 100/150/false", r.Bytes(), r.Requested(), r.Satisfied())
	}
	if err := r.Grow(1); !errors.Is(err, ErrMemoryLimit) {
		t.Fatalf("Grow beyond limit err=%v want ErrMemoryLimit", err)
	}
	if r.Bytes() != 100 {
		t.Fatalf("bytes after failed Grow=%d want 100", r.Bytes())
	}
	if _, err := b.Reserve(context.Background(), MemoryHeap, 10); err == nil {
		t.Fatal("bounded Reserve with no space must fail")
	}
	if err := r.Release(); err != nil {
		t.Fatal(err)
	}

	r2, err := b.Reserve(context.Background(), MemoryHeap, 40)
	if err != nil {
		t.Fatal(err)
	}
	if !r2.Satisfied() || r2.Bytes() != 40 {
		t.Fatalf("full grant bytes=%d satisfied=%v", r2.Bytes(), r2.Satisfied())
	}
	if err := r2.Grow(30); err != nil {
		t.Fatalf("Grow: %v", err)
	}
	if r2.Bytes() != 70 || b.Stats().Usage.HeapBytes != 70 || b.Stats().Grows != 1 {
		t.Fatalf("after Grow bytes=%d usage=%d grows=%d want 70/70/1", r2.Bytes(), b.Stats().Usage.HeapBytes, b.Stats().Grows)
	}
	if err := r2.Grow(-1); err == nil {
		t.Fatal("negative Grow must fail")
	}
	if err := r2.Release(); err != nil {
		t.Fatal(err)
	}
	if err := r2.Grow(1); err == nil {
		t.Fatal("Grow after Release must fail")
	}
}
