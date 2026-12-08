package inference

import (
	"context"
	"sync/atomic"
	"testing"
)

func TestRequestSchedulerIdempotencyNoDuplicateExecution(t *testing.T) {
	var calls atomic.Int32
	s, err := NewRequestScheduler(SchedulerConfig{Workers: 1, QueueSize: 8, MaxWait: 1000}, func(ctx context.Context, in any) (any, error) {
		calls.Add(1)
		return in, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	meta := RequestMeta{IdempotencyKey: "same"}
	ch1, err := s.SubmitRequest(context.Background(), 1, meta)
	if err != nil {
		t.Fatal(err)
	}
	r1 := <-ch1
	if r1.Err != nil {
		t.Fatalf("err %v", r1.Err)
	}
	// submit ulang setelah selesai: harus pakai hasil completed, tanpa eksekusi ulang.
	ch2, err := s.SubmitRequest(context.Background(), 1, meta)
	if err != nil {
		t.Fatal(err)
	}
	r2 := <-ch2
	if r2.Err != nil {
		t.Fatalf("err %v", r2.Err)
	}
	if calls.Load() != 1 {
		t.Fatalf("calls=%d want 1", calls.Load())
	}
}
