package inference

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestRequestSchedulerAdaptiveAdmission(t *testing.T) {
	// MaxQueue 10 but adaptive min 1 under high memory pressure should tighten.
	started := make(chan struct{})
	release := make(chan struct{})
	var releaseOnce sync.Once
	unblock := func() { releaseOnce.Do(func() { close(release) }) }

	s, err := NewRequestSchedulerWithAdmission(
		SchedulerConfig{Workers: 1, QueueSize: 10},
		AdmissionConfig{
			MaxQueue:           10,
			MaxActiveRequests:  10,
			MaxReservedKVBytes: 100,
			Adaptive:           true,
			AdaptiveMinQueue:   1,
		},
		func(ctx context.Context, in any) (any, error) {
			close(started)
			select {
			case <-release:
				return in, nil
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		},
	)
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	defer unblock()

	// Keep the first request executing so its 99-byte KV reservation remains
	// live while the second request attempts admission. This avoids a timing
	// race where an immediate inference callback releases the reservation
	// before the second SubmitRequest runs.
	first, err := s.SubmitRequest(
		context.Background(),
		1,
		RequestMeta{Cost: CostEstimate{KVBytes: 99, PromptTokens: 1, MaxNewTokens: 1}},
	)
	if err != nil {
		t.Fatalf("submit1: %v", err)
	}
	select {
	case <-started:
	case <-time.After(5 * time.Second):
		t.Fatal("first request did not enter inference")
	}

	// The first request still holds 99 of 100 reserved KV bytes, so another
	// 99-byte request must be rejected deterministically.
	_, err = s.SubmitRequest(
		context.Background(),
		2,
		RequestMeta{Cost: CostEstimate{KVBytes: 99, PromptTokens: 1, MaxNewTokens: 1}},
	)
	if err == nil || !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("expected adaptive/budget rejection while first reservation is active, got %v", err)
	}

	unblock()
	select {
	case result := <-first:
		if result == nil || result.Err != nil {
			t.Fatalf("first request result = %+v, want successful completion", result)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("first request did not finish after releasing inference")
	}
}
