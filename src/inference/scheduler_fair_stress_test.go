package inference

import (
	"testing"
	"time"
)

func TestFairQueueAgingPreventsStarvation(t *testing.T) {
	q := NewFairQueue(100)
	now := time.Now()
	// low priority enqueued long ago
	oldLow := scheduledRequest{id: 1, meta: RequestMeta{Priority: PriorityLow}, result: make(chan *Result, 1)}
	if err := q.Push(oldLow, now.Add(-10*time.Second)); err != nil {
		t.Fatal(err)
	}
	// many high priority enqueued now
	for i := 0; i < 5; i++ {
		r := scheduledRequest{id: int64(10 + i), meta: RequestMeta{Priority: PriorityHigh}, result: make(chan *Result, 1)}
		if err := q.Push(r, now); err != nil {
			t.Fatal(err)
		}
	}
	got, ok := q.Pop(now)
	if !ok {
		t.Fatal("expected item")
	}
	if got.id != 1 {
		t.Fatalf("expected aged low-priority to win, got id=%d", got.id)
	}
}
