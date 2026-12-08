package inference

import (
	"context"
	"testing"
)

func TestRunBatchSequentialPreservesOrderAndCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	r1 := &scheduledRequest{id: 1, ctx: context.Background(), result: make(chan *Result, 1)}
	r2 := &scheduledRequest{id: 2, ctx: ctx, result: make(chan *Result, 1)}
	var order []int64
	RunBatchSequential(context.Background(), []*scheduledRequest{r1, r2}, func(r *scheduledRequest) {
		order = append(order, r.id)
		r.result <- &Result{ID: r.id, Data: r.id}
	})
	if len(order) != 1 || order[0] != 1 {
		t.Fatalf("order=%v", order)
	}
	res := <-r2.result
	if res.Err == nil {
		t.Fatal("expected cancellation")
	}
}
