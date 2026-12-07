package inference

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestRequestSchedulerBasic(t *testing.T) {
	s, err := NewRequestScheduler(SchedulerConfig{Workers: 2, QueueSize: 8, MaxWait: 50 * time.Millisecond}, dummyInfer)
	if err != nil {
		t.Fatalf("NewRequestScheduler: %v", err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer s.Close()
	ch, err := s.Submit(context.Background(), 7)
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	res := <-ch
	if res.Err != nil || res.Data.(int) != 14 {
		t.Fatalf("res=%+v", res)
	}
}

func TestRequestSchedulerOverloadAndCancellation(t *testing.T) {
	block := make(chan struct{})
	s, err := NewRequestScheduler(SchedulerConfig{Workers: 1, QueueSize: 1, MaxWait: 20 * time.Millisecond}, func(ctx context.Context, in any) (any, error) {
		select {
		case <-block:
			return in, nil
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	})
	if err != nil {
		t.Fatalf("NewRequestScheduler: %v", err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer s.Close()

	_, _ = s.Submit(context.Background(), 1)   // in-flight
	_, _ = s.Submit(context.Background(), 2)   // queued
	_, err = s.Submit(context.Background(), 3) // should hit max wait
	if !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("expected overload rejection, got %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err = s.Submit(ctx, 4)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected canceled, got %v", err)
	}
	close(block)
}

func TestRequestSchedulerLoadNoCrossContamination(t *testing.T) {
	s, err := NewRequestScheduler(SchedulerConfig{Workers: 4, QueueSize: 64, MaxWait: 200 * time.Millisecond}, func(_ context.Context, in any) (any, error) {
		v := in.(int)
		return v * v, nil
	})
	if err != nil {
		t.Fatalf("NewRequestScheduler: %v", err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer s.Close()

	const n = 200
	results := make([]<-chan *Result, n)
	for i := 0; i < n; i++ {
		ch, err := s.Submit(context.Background(), i)
		if err != nil {
			t.Fatalf("submit %d: %v", i, err)
		}
		results[i] = ch
	}
	for i := 0; i < n; i++ {
		res := <-results[i]
		if res.Err != nil {
			t.Fatalf("result %d err: %v", i, res.Err)
		}
		got := res.Data.(int)
		want := i * i
		if got != want {
			t.Fatalf("cross-contamination: i=%d got=%d want=%d", i, got, want)
		}
	}
	st := s.Stats()
	if st.RequestsCompleted != n {
		t.Fatalf("completed=%d want=%d", st.RequestsCompleted, n)
	}
	if st.ActiveRequests != 0 {
		t.Fatalf("active=%d want 0", st.ActiveRequests)
	}
}

func TestRequestSchedulerQueueTimeoutMaxWait(t *testing.T) {
	s, err := NewRequestScheduler(SchedulerConfig{Workers: 1, QueueSize: 0, MaxWait: 10 * time.Millisecond}, slowInfer(200*time.Millisecond))
	if err != nil {
		t.Fatalf("NewRequestScheduler: %v", err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer s.Close()
	_, _ = s.Submit(context.Background(), 1) // occupies worker, queue size 0
	_, err = s.Submit(context.Background(), 2)
	if !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("expected max wait exhaustion, got %v", err)
	}
	_ = errors.New
	_ = sync.Mutex{}
}
