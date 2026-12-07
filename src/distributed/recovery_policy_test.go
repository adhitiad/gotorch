package distributed

import (
	"context"
	"crypto/tls"
	"errors"
	"fmt"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestRecoveryPolicyMarksDeadWorker(t *testing.T) {
	wm := NewWorkerManager(WorldID{RunID: "run-1", Epoch: 1, WorldSize: 3}, DefaultResourceLimits())

	// Register 3 workers
	for i := uint32(0); i < 3; i++ {
		wid := fmt.Sprintf("w%d", i)
		id := Identity{
			RunID:     "run-1",
			WorkerID:  wid,
			Rank:      i,
			WorldSize: 3,
			Epoch:     1,
		}
		if err := wm.Register(id); err != nil {
			t.Fatalf("Register: %v", err)
		}
		if err := wm.Activate(WorkerID(wid)); err != nil {
			t.Fatalf("Activate: %v", err)
		}
	}

	// All workers are alive initially
	if wm.Len() != 3 {
		t.Fatalf("Len = %d, want 3", wm.Len())
	}

	// Simulate worker 1 failing by marking its last seen far in the past
	wm.mu.Lock()
	member, ok := wm.members[WorkerID("w1")]
	if !ok {
		t.Fatal("worker w1 not found")
	}
	member.LastSeen = time.Now().Add(-2 * wm.limits.HeartbeatTimeout)
	wm.mu.Unlock()

	// Run stale check
	stale := wm.CheckStale(time.Now())
	if len(stale) != 1 {
		t.Fatalf("stale workers = %d, want 1", len(stale))
	}
	if stale[0] != WorkerID("w1") {
		t.Fatalf("stale worker = %s, want w1", stale[0])
	}

	// Verify worker 1 is now failed
	member = wm.Member(WorkerID("w1"))
	if member == nil {
		t.Fatal("worker w1 not found")
	}
	if member.State != MemberStateFailed {
		t.Fatalf("worker w1 state = %s, want Failed", member.State)
	}
}

func TestRetryBudgetExhaustion(t *testing.T) {
	budget := NewRetryBudget(3, time.Minute)
	key := IdempotencyKey("op-1")

	// First 3 attempts should succeed
	for i := 0; i < 3; i++ {
		if !budget.CanRetry(key) {
			t.Fatalf("attempt %d: budget should be available", i+1)
		}
		if !budget.Consume(key) {
			t.Fatalf("attempt %d: budget should be consumable", i+1)
		}
	}

	// 4th attempt should fail
	if budget.CanRetry(key) {
		t.Fatal("4th attempt: budget should be exhausted")
	}
	if budget.Consume(key) {
		t.Fatal("4th attempt: consume should fail")
	}
}

func TestRetryBudgetReset(t *testing.T) {
	budget := NewRetryBudget(1, time.Minute)
	key := IdempotencyKey("op-1")

	// Consume the only attempt
	if !budget.Consume(key) {
		t.Fatal("first attempt: budget should be consumable")
	}
	if budget.CanRetry(key) {
		t.Fatal("after consume: budget should be exhausted")
	}

	// Reset and try again
	budget.Reset(key)
	if !budget.CanRetry(key) {
		t.Fatal("after reset: budget should be available")
	}
	if !budget.Consume(key) {
		t.Fatal("after reset: budget should be consumable")
	}
}

func TestRetryExecutorSucceeds(t *testing.T) {
	budget := NewRetryBudget(3, time.Minute)
	store := NewIdempotencyStore(time.Minute)
	executor := NewRetryExecutor(DefaultRetryPolicy(), budget, store)

	key := IdempotencyKey("op-1")
	attempts := 0

	err := executor.Execute(context.Background(), key, func() error {
		attempts++
		if attempts < 3 {
			return errs.ErrResourceExhausted
		}
		return nil
	})

	if err != nil {
		t.Fatalf("Execute: %v", err)
	}
	if attempts != 3 {
		t.Fatalf("attempts = %d, want 3", attempts)
	}
}

func TestRetryExecutorZeroPolicyStillExecutes(t *testing.T) {
	executor := NewRetryExecutor(RetryPolicy{}, nil, nil)
	attempts := 0
	err := executor.Execute(context.Background(), IdempotencyKey("op-zero"), func() error {
		attempts++
		return nil
	})
	if err != nil {
		t.Fatalf("Execute with zero policy: %v", err)
	}
	if attempts != 1 {
		t.Fatalf("attempts = %d, want 1 (zero policy must not skip execution)", attempts)
	}
}

func TestRetryExecutorExhaustsBudget(t *testing.T) {
	budget := NewRetryBudget(2, time.Minute)
	store := NewIdempotencyStore(time.Minute)
	executor := NewRetryExecutor(DefaultRetryPolicy(), budget, store)

	key := IdempotencyKey("op-1")

	err := executor.Execute(context.Background(), key, func() error {
		return errors.New("persistent error")
	})

	if err == nil {
		t.Fatal("Execute should fail after budget exhausted")
	}
}

func TestIdempotencyStore(t *testing.T) {
	store := NewIdempotencyStore(time.Minute)

	key := IdempotencyKey("op-1")

	// First call should not have result
	if _, ok := store.Get(key); ok {
		t.Fatal("first Get: key should not exist")
	}

	// Store result
	store.Set(key, "result-1")

	// Second call should return result
	result, ok := store.Get(key)
	if !ok {
		t.Fatal("second Get: key should not exist")
	}
	if result != "result-1" {
		t.Fatalf("result = %v, want result-1", result)
	}

	// Delete and verify
	store.Delete(key)
	if _, ok := store.Get(key); ok {
		t.Fatal("after Delete: key should not exist")
	}
}

func TestTLSConfigDtypes(t *testing.T) {
	// Test default config
	config := DefaultTLSConfig()
	if config.Policy != TLSPolicyDisabled {
		t.Fatalf("default Policy = %v, want Disabled", config.Policy)
	}

	// Test with custom config
	config = TLSConfig{
		Policy:     TLSPolicyRequired,
		MinVersion: tls.VersionTLS12,
		MaxVersion: tls.VersionTLS13,
		ClientAuth: tls.RequireAndVerifyClientCert,
	}
	if !config.IsTLSEnabled() {
		t.Fatal("IsTLSEnabled should be true when policy is Required")
	}
	if !config.IsTLSRequired() {
		t.Fatal("IsTLSRequired should be true when policy is Required")
	}
}

func TestTLSConfigDisabled(t *testing.T) {
	config := DefaultTLSConfig()
	if config.IsTLSEnabled() {
		t.Fatal("IsTLSEnabled should be false when disabled")
	}
	if config.IsTLSRequired() {
		t.Fatal("IsTLSRequired should be false when disabled")
	}
}

var _ = errs.ErrInvalidArgument
