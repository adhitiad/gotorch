package inference

import (
	"context"
	"testing"
	"time"
)

func TestRequestSchedulerMixedPriorityBoundedWaiting(t *testing.T) {
	block := make(chan struct{})
	s, err := NewRequestSchedulerFull(SchedulerConfig{Workers: 1, QueueSize: 64, MaxWait: 2 * time.Second}, AdmissionConfig{MaxQueue: 64}, FairnessConfig{}, func(ctx context.Context, in any) (any, error) {
		if in.(string) == "blocker" {
			select {
			case <-block:
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		} else {
			time.Sleep(2 * time.Millisecond)
		}
		return in, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer func() {
		select {
		case <-block:
		default:
			close(block)
		}
		_ = s.Close()
	}()

	_, err = s.SubmitRequest(context.Background(), "blocker", RequestMeta{Class: RequestClassBatch, Priority: PriorityNormal})
	if err != nil {
		t.Fatal(err)
	}
	time.Sleep(10 * time.Millisecond)
	lowCh, err := s.SubmitRequest(context.Background(), "low", RequestMeta{Class: RequestClassBackground, Priority: PriorityLow})
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 10; i++ {
		_, err := s.SubmitRequest(context.Background(), "high", RequestMeta{Class: RequestClassInteractive, Priority: PriorityHigh})
		if err != nil {
			t.Fatalf("submit high %d: %v", i, err)
		}
	}
	close(block)
	select {
	case res := <-lowCh:
		if res.Err != nil {
			t.Fatalf("low err: %v", res.Err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("low priority starved")
	}
}
