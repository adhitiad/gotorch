package inference

import (
	"container/heap"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// FairnessConfig mengatur fairness scheduler.
type FairnessConfig struct {
	MaxPerClass map[RequestClass]int
	AgingWindow time.Duration
}

func (c FairnessConfig) Validate() error {
	for class, n := range c.MaxPerClass {
		if !class.Valid() {
			return fmt.Errorf("%w: invalid request class %q", errs.ErrInvalidArgument, class)
		}
		if n < 0 {
			return fmt.Errorf("%w: per-class limit must not be negative", errs.ErrInvalidArgument)
		}
	}
	if c.AgingWindow < 0 {
		return fmt.Errorf("%w: aging window must not be negative", errs.ErrInvalidArgument)
	}
	return nil
}

type fairItem struct {
	req      scheduledRequest
	enqueued time.Time
	seq      int64
	index    int
}

type fairHeap []*fairItem

func (h fairHeap) Len() int { return len(h) }
func (h fairHeap) Less(i, j int) bool {
	pi := effectivePriority(h[i].req.meta, h[i].enqueued)
	pj := effectivePriority(h[j].req.meta, h[j].enqueued)
	if pi != pj {
		return pi > pj
	}
	// earlier deadline first when priorities equal
	di := h[i].req.meta.Deadline
	dj := h[j].req.meta.Deadline
	if !di.IsZero() || !dj.IsZero() {
		if di.IsZero() {
			return false
		}
		if dj.IsZero() {
			return true
		}
		if !di.Equal(dj) {
			return di.Before(dj)
		}
	}
	return h[i].seq < h[j].seq
}
func (h fairHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i]; h[i].index = i; h[j].index = j }
func (h *fairHeap) Push(x any)   { item := x.(*fairItem); item.index = len(*h); *h = append(*h, item) }
func (h *fairHeap) Pop() any {
	old := *h
	n := len(old)
	item := old[n-1]
	old[n-1] = nil
	item.index = -1
	*h = old[:n-1]
	return item
}

func effectivePriority(meta RequestMeta, enqueued time.Time) int {
	return effectivePriorityAt(meta, enqueued, time.Now(), 10*time.Millisecond)
}

func effectivePriorityAt(meta RequestMeta, enqueued, now time.Time, window time.Duration) int {
	p := int(meta.Priority)
	if window <= 0 {
		window = 100 * time.Millisecond
	}
	age := now.Sub(enqueued)
	if age > 0 {
		p += int(age / window)
	}
	return p
}

// FairQueue adalah antrean bounded dengan prioritas + aging.
type FairQueue struct {
	h     fairHeap
	seq   int64
	limit int
}

func NewFairQueue(limit int) *FairQueue { return &FairQueue{limit: limit} }
func (q *FairQueue) Len() int {
	if q == nil {
		return 0
	}
	return q.h.Len()
}
func (q *FairQueue) Push(req scheduledRequest, now time.Time) error {
	if q == nil {
		return fmt.Errorf("%w: nil fair queue", errs.ErrInvalidArgument)
	}
	if q.limit > 0 && len(q.h) >= q.limit {
		return fmt.Errorf("%w: scheduler queue full", errs.ErrResourceExhausted)
	}
	q.seq++
	heap.Push(&q.h, &fairItem{req: req, enqueued: now, seq: q.seq})
	return nil
}
func (q *FairQueue) Pop(now time.Time) (scheduledRequest, bool) {
	req, dropped, ok := q.PopWithDropped(now)
	for _, d := range dropped {
		select {
		case d.result <- &Result{ID: d.id, Err: fmt.Errorf("%w: request deadline expired", errs.ErrInvalidArgument)}:
		default:
		}
	}
	return req, ok
}

// PopWithDropped sama seperti Pop tetapi request kedaluwarsa yang
// dibuang dikembalikan sebagai dropped TANPA mengirim hasil apa pun
// ke channel mereka; pemanggil yang memiliki accounting eksternal
// (admission, kuota, waiter duplikat) harus menyelesaikan dropped
// sendiri sebelum membuangnya.
func (q *FairQueue) PopWithDropped(now time.Time) (scheduledRequest, []scheduledRequest, bool) {
	if q == nil || len(q.h) == 0 {
		return scheduledRequest{}, nil, false
	}
	// drop expired deadlines
	var dropped []scheduledRequest
	for len(q.h) > 0 {
		item := heap.Pop(&q.h).(*fairItem)
		if !item.req.meta.Deadline.IsZero() && now.After(item.req.meta.Deadline) {
			dropped = append(dropped, item.req)
			continue
		}
		return item.req, dropped, true
	}
	return scheduledRequest{}, dropped, false
}
