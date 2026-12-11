package inference

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestModelRuntimeCloseUnblocksQueuedWaiter(t *testing.T) {
	block := make(chan struct{})
	be := &fakeBackend{inferFn: func(ctx context.Context, in any) (any, error) {
		select {
		case <-block:
			return in, nil
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}}
	rt, _ := NewModelRuntime(testIdentity(), testCaps(), ModelLimits{MaxInFlight: 1, MaxQueue: 1, WorkspaceBytesPerRun: 1}, be)
	_ = rt.Load(context.Background())
	done1 := make(chan error, 1)
	go func() { _, err := rt.Run(context.Background(), 1); done1 <- err }()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) && rt.Stats().InFlight != 1 {
		time.Sleep(5 * time.Millisecond)
	}
	done2 := make(chan error, 1)
	go func() { _, err := rt.Run(context.Background(), 2); done2 <- err }()
	deadline = time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) && rt.Stats().Queued != 1 {
		time.Sleep(5 * time.Millisecond)
	}
	// Close harus membangunkan waiter antrean.
	go func() {
		time.Sleep(20 * time.Millisecond)
		close(block)
	}()
	if err := rt.Close(context.Background()); err != nil {
		t.Fatalf("Close: %v", err)
	}
	err2 := <-done2
	if err2 == nil || (!errors.Is(err2, errs.ErrInvalidState) && !errors.Is(err2, context.Canceled)) {
		t.Fatalf("queued waiter err=%v want invalid state/canceled", err2)
	}
	<-done1
}

func TestModelRuntimeValidation(t *testing.T) {
	be := &fakeBackend{}
	if _, err := NewModelRuntime(ModelIdentity{}, testCaps(), testLimits(), be); err == nil {
		t.Fatal("expected identity validation error")
	}
	if _, err := NewModelRuntime(testIdentity(), testCaps(), ModelLimits{}, be); err == nil {
		t.Fatal("expected limits validation error")
	}
	if _, err := NewModelRuntime(testIdentity(), testCaps(), testLimits(), nil); err == nil {
		t.Fatal("expected nil backend error")
	}
	rt, _ := NewModelRuntime(testIdentity(), testCaps(), testLimits(), be)
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if err := rt.Load(nil); err == nil {
		t.Fatal("expected nil ctx error")
	}
}

func TestModelRuntimeStatsDurations(t *testing.T) {
	be := &fakeBackend{inferFn: func(ctx context.Context, in any) (any, error) {
		time.Sleep(2 * time.Millisecond)
		return in, nil
	}}
	rt, err := NewModelRuntime(testIdentity(), testCaps(), ModelLimits{MaxInFlight: 1, MaxQueue: 1, WorkspaceBytesPerRun: 1}, be)
	if err != nil {
		t.Fatal(err)
	}
	if err := rt.Load(context.Background()); err != nil {
		t.Fatal(err)
	}
	if _, err := rt.Run(context.Background(), "ok"); err != nil {
		t.Fatal(err)
	}
	s := rt.Snapshot().Stats
	if s.Submitted != 1 || s.Completed != 1 || s.Failed != 0 || s.Rejected != 0 {
		t.Fatalf("stats=%+v", s)
	}
	if s.RunNS <= 0 || s.LastRunNS <= 0 {
		t.Fatalf("expected run duration stats, got %+v", s)
	}
	if s.QueueWaitNS < 0 {
		t.Fatalf("queue wait must be non-negative, got %+v", s)
	}
}
