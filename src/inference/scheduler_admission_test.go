package inference

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestRequestSchedulerAdmissionBudget(t *testing.T) {
	s, err := NewRequestSchedulerWithAdmission(SchedulerConfig{Workers: 1, QueueSize: 8}, AdmissionConfig{MaxQueue: 8, MaxQueuedTokens: 10}, func(ctx context.Context, in any) (any, error) { return in, nil })
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer s.Close()

	_, err = s.SubmitRequest(context.Background(), 1, RequestMeta{Cost: CostEstimate{PromptTokens: 6, MaxNewTokens: 6}})
	if err == nil || !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("expected token budget rejection, got %v", err)
	}
}

func TestRequestSchedulerDeadlineExpired(t *testing.T) {
	s, err := NewRequestScheduler(SchedulerConfig{Workers: 1, QueueSize: 1, MaxWait: time.Second}, func(ctx context.Context, in any) (any, error) { return in, nil })
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	_, err = s.SubmitRequest(context.Background(), 1, RequestMeta{Deadline: time.Now().Add(-time.Second)})
	if err == nil {
		t.Fatal("expected deadline rejection")
	}
}

func TestRequestSchedulerCancellationReleasesReservation(t *testing.T) {
	block := make(chan struct{})
	s, err := NewRequestSchedulerWithAdmission(SchedulerConfig{Workers: 1, QueueSize: 4}, AdmissionConfig{MaxQueue: 4, MaxQueuedTokens: 100, MaxReservedKVBytes: 100}, func(ctx context.Context, in any) (any, error) {
		select {
		case <-block:
			return in, nil
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	ch, err := s.SubmitRequest(ctx, 1, RequestMeta{Cost: CostEstimate{PromptTokens: 1, MaxNewTokens: 1, KVBytes: 10}})
	if err != nil {
		t.Fatal(err)
	}
	cancel()
	res := <-ch
	if res.Err == nil {
		t.Fatal("expected cancellation error")
	}
	time.Sleep(20 * time.Millisecond)
	close(block)
	_ = s.Close()
	s.mu.Lock()
	qt, kv := s.adm.queuedTokens, s.adm.reservedKV
	s.mu.Unlock()
	if qt != 0 || kv != 0 {
		t.Fatalf("reservation leak queuedTokens=%d kv=%d", qt, kv)
	}
}

func TestRequestSchedulerQueueFullDeterministic(t *testing.T) {
	block := make(chan struct{})
	s, err := NewRequestScheduler(SchedulerConfig{Workers: 1, QueueSize: 1}, func(ctx context.Context, in any) (any, error) { <-block; return in, nil })
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer func() { close(block); _ = s.Close() }()

	// Isi worker lalu antrean; jeda kecil agar worker sempat dequeue item pertama.
	if _, err := s.Submit(context.Background(), 1); err != nil {
		t.Fatalf("submit1: %v", err)
	}
	time.Sleep(20 * time.Millisecond)
	if _, err := s.Submit(context.Background(), 2); err != nil {
		t.Fatalf("submit2: %v", err)
	}
	_, err = s.Submit(context.Background(), 3)
	if err == nil || !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("expected queue full, got %v", err)
	}
}
