package distributed

import (
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// MessageDedupe menolak duplikat (worker, sequence) dalam jendela terbatas.
// Ini primitif idempotensi penerima; transport jaringan tetap at-least-once.
type MessageDedupe struct {
	mu      sync.Mutex
	seen    map[WorkerID]map[uint64]struct{}
	maxSize int
}

// NewMessageDedupe membuat dedupe dengan batas entri per worker.
func NewMessageDedupe(maxSize int) (*MessageDedupe, error) {
	if maxSize <= 0 {
		return nil, fmt.Errorf("%w: dedupe max size must be positive", errs.ErrInvalidArgument)
	}
	return &MessageDedupe{seen: make(map[WorkerID]map[uint64]struct{}), maxSize: maxSize}, nil
}

// Mark returns true if message has not been seen before.
func (d *MessageDedupe) Mark(worker WorkerID, sequence uint64) bool {
	if d == nil {
		return true
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	bucket := d.seen[worker]
	if bucket == nil {
		bucket = make(map[uint64]struct{})
		d.seen[worker] = bucket
	}
	if _, exists := bucket[sequence]; exists {
		return false
	}
	if len(bucket) >= d.maxSize {
		// Buang satu entri arbitrer untuk menjaga batas memori.
		for k := range bucket {
			delete(bucket, k)
			break
		}
	}
	bucket[sequence] = struct{}{}
	return true
}
