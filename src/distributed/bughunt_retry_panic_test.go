package distributed

import (
	"context"
	"strings"
	"testing"
	"time"
)

// Regresi D2-3: panic pemimpin singleflight tidak boleh meracuni
// flight selamanya. Pemimpin dan pengikut menerima error yang
// memuat panic; panggilan berikutnya dengan kunci sama boleh
// menjadi pemimpin baru.
func TestRetryExecutorSingleflightLeaderPanicCleansUp(t *testing.T) {
	executor := NewRetryExecutor(RetryPolicy{}, NewRetryBudget(10, time.Minute), NewIdempotencyStore(time.Minute))
	entered := make(chan struct{})
	release := make(chan struct{})
	panicFn := func() error {
		close(entered)
		<-release
		panic("leader-boom-42")
	}
	leaderErr := make(chan error, 1)
	var leaderPanicked bool
	go func() {
		defer func() {
			if p := recover(); p != nil {
				leaderPanicked = true
				leaderErr <- nil
				return
			}
		}()
		leaderErr <- executor.Execute(context.Background(), "panic-key", panicFn)
	}()
	<-entered

	followerCtx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	followerErr := make(chan error, 1)
	go func() {
		followerErr <- executor.Execute(followerCtx, "panic-key", func() error { return nil })
	}()
	// Beri waktu pengikut menumpuk di flight pemimpin.
	time.Sleep(100 * time.Millisecond)
	close(release)

	if leaderPanicked {
		t.Fatal("leader Execute panicked to caller, want panic converted to error")
	}
	select {
	case err := <-leaderErr:
		if err == nil || !strings.Contains(err.Error(), "leader-boom-42") {
			t.Fatalf("leader err = %v, want error memuat panic", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("leader did not return after panic")
	}
	select {
	case err := <-followerErr:
		if err == nil || !strings.Contains(err.Error(), "leader-boom-42") {
			t.Fatalf("follower err = %v, want error memuat panic pemimpin", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("follower hangs on poisoned flight after leader panic")
	}

	// Kunci yang sama boleh dicoba lagi sebagai pemimpin baru.
	ctx, cancel2 := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel2()
	if err := executor.Execute(ctx, "panic-key", func() error { return nil }); err != nil {
		t.Fatalf("Execute after panic flight = %v, want success as new leader", err)
	}
}
