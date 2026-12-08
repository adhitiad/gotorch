package inference

import (
	"testing"
	"time"
)

func TestFairQueuePriorityAndDeadlineExpiry(t *testing.T) {
	q := NewFairQueue(10)
	now := time.Now()
	low := scheduledRequest{id: 1, meta: RequestMeta{Priority: PriorityLow}, result: make(chan *Result, 1)}
	high := scheduledRequest{id: 2, meta: RequestMeta{Priority: PriorityHigh}, result: make(chan *Result, 1)}
	expired := scheduledRequest{id: 3, meta: RequestMeta{Priority: PriorityHigh, Deadline: now.Add(-time.Second)}, result: make(chan *Result, 1)}
	if err := q.Push(low, now); err != nil {
		t.Fatal(err)
	}
	if err := q.Push(expired, now); err != nil {
		t.Fatal(err)
	}
	if err := q.Push(high, now); err != nil {
		t.Fatal(err)
	}
	got, ok := q.Pop(now)
	if !ok || got.id != 2 {
		t.Fatalf("expected high priority id=2, got %+v ok=%v", got, ok)
	}
	got, ok = q.Pop(now)
	if !ok || got.id != 1 {
		t.Fatalf("expected low id=1, got %+v ok=%v", got, ok)
	}
	// expired was dropped
	res := <-expired.result
	if res.Err == nil {
		t.Fatal("expected deadline error")
	}
}
