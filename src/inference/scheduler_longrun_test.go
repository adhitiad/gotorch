package inference

import (
	"context"
	"testing"
	"time"
)

func TestRequestSchedulerLongDurationBounded(t *testing.T) {
	if testing.Short() {
		t.Skip("short")
	}
	s, err := NewRequestSchedulerFull(SchedulerConfig{Workers: 2, QueueSize: 16, MaxWait: 200 * time.Millisecond}, AdmissionConfig{MaxQueue: 16}, FairnessConfig{}, func(ctx context.Context, in any) (any, error) {
		return in, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	for i := 0; i < 500; i++ {
		ch, err := s.SubmitRequest(context.Background(), i, RequestMeta{Class: RequestClassInteractive, Priority: PriorityNormal, Cost: CostEstimate{PromptTokens: 1, MaxNewTokens: 1}})
		if err != nil {
			t.Fatalf("submit %d: %v", i, err)
		}
		r := <-ch
		if r.Err != nil || r.Data.(int) != i {
			t.Fatalf("i=%d res=%+v", i, r)
		}
	}
	st := s.Stats()
	if st.ActiveRequests != 0 || st.RequestsCompleted != 500 {
		t.Fatalf("stats=%+v", st)
	}
}
