package distributed

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// Regresi bug-hunt 2026-12-12 (C2): singleflight RetryExecutor harus
// membagikan hasil kegagalan pemimpin kepada pengikut konkuren.
// Sebelum fix, pemimpin yang gagal tidak menyimpan apa pun sehingga
// setiap pengikut bangun dan mengeksekusi fn lagi (N kali eksekusi).
func TestRetryExecutorSingleflightSharesLeaderError(t *testing.T) {
	executor := NewRetryExecutor(RetryPolicy{}, NewRetryBudget(10, time.Minute), NewIdempotencyStore(time.Minute))
	sentinel := errors.New("boom non-retryable")
	var calls atomic.Int64
	entered := make(chan struct{})
	release := make(chan struct{})
	var once sync.Once
	fn := func() error {
		calls.Add(1)
		once.Do(func() { close(entered) })
		<-release
		return sentinel
	}
	const callers = 8
	start := make(chan struct{})
	errsCh := make(chan error, callers)
	var wg sync.WaitGroup
	for i := 0; i < callers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			errsCh <- executor.Execute(context.Background(), "key-1", fn)
		}()
	}
	close(start)
	<-entered
	// Beri waktu semua pengikut menumpuk di dalam flight pemimpin.
	time.Sleep(100 * time.Millisecond)
	close(release)
	wg.Wait()
	close(errsCh)
	for err := range errsCh {
		if !errors.Is(err, sentinel) {
			t.Fatalf("caller err = %v, want shared sentinel %v", err, sentinel)
		}
	}
	if got := calls.Load(); got != 1 {
		t.Fatalf("fn executed %d times for %d concurrent callers, want exactly 1 (singleflight)", got, callers)
	}
}

// Regresi bug-hunt 2026-12-12 (C5a): resetInterval == 0 sebelumnya
// membuat maybeReset selalu me-reset semua budget pada setiap
// panggilan, sehingga budget tidak pernah habis. Nol berarti tidak
// ada reset periodik.
func TestRetryBudgetZeroIntervalNeverResets(t *testing.T) {
	budget := NewRetryBudget(2, 0)
	if !budget.Consume("k") || !budget.Consume("k") {
		t.Fatal("first two Consume calls must succeed")
	}
	if budget.Consume("k") {
		t.Fatal("third Consume with zero reset interval must be exhausted, got success (budget infinitely resets)")
	}
	if budget.CanRetry("k") {
		t.Fatal("CanRetry must stay false until manual Reset when interval is zero")
	}
	budget.Reset("k")
	if !budget.Consume("k") {
		t.Fatal("Consume after manual Reset must succeed")
	}
}

// Regresi bug-hunt 2026-12-12 (C5b): reset periodik sebelumnya hanya
// mengembalikan nilai tanpa pernah menghapus kunci lama; map
// remaining tumbuh tanpa batas. Reset kini membersihkan map.
func TestRetryBudgetResetClearsStaleKeys(t *testing.T) {
	budget := NewRetryBudget(1, 20*time.Millisecond)
	for i := 0; i < 50; i++ {
		key := IdempotencyKey(time.Now().Format("20060102-150405.000000000") + string(rune(i)))
		budget.Consume(key)
	}
	budget.mu.Lock()
	before := len(budget.remaining)
	budget.mu.Unlock()
	time.Sleep(30 * time.Millisecond)
	// Satu panggilan sesudah interval memicu reset yang membersihkan.
	budget.CanRetry("fresh")
	budget.mu.Lock()
	after := len(budget.remaining)
	budget.mu.Unlock()
	if before < 40 {
		t.Fatalf("fixture: remaining before reset = %d, want >= 40 distinct keys", before)
	}
	if after > 2 {
		t.Fatalf("remaining after reset = %d keys, want <= 2 (stale keys cleared)", after)
	}
}
