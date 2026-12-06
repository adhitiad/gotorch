package distributed

import (
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// dedupeKey adalah kunci satu pesan kolektif: sequence kolektif plus
// identitas chunk di dalamnya. Banyak pesan sah berbagi satu sequence
// (chunk data dan ack), sehingga sequence saja tidak cukup sebagai kunci.
type dedupeKey struct {
	sequence uint64
	op       uint8
	kind     uint8
	chunk    uint16
}

// MessageDedupe menolak duplikat (worker, sequence, op, kind, chunk) dalam
// jendela terbatas. Ini primitif idempotensi penerima; transport jaringan
// tetap at-least-once.
type MessageDedupe struct {
	mu      sync.Mutex
	seen    map[WorkerID]map[dedupeKey]struct{}
	maxSize int
}

// NewMessageDedupe membuat dedupe dengan batas entri per worker.
func NewMessageDedupe(maxSize int) (*MessageDedupe, error) {
	if maxSize <= 0 {
		return nil, fmt.Errorf("%w: dedupe max size must be positive", errs.ErrInvalidArgument)
	}
	return &MessageDedupe{seen: make(map[WorkerID]map[dedupeKey]struct{}), maxSize: maxSize}, nil
}

// Mark returns true if message has not been seen before.
func (d *MessageDedupe) Mark(worker WorkerID, sequence uint64) bool {
	return d.MarkMessage(worker, sequence, 0, 0, 0)
}

// MarkMessage returns true if this exact collective message (sequence, op,
// kind, chunk) has not been seen before from this worker.
func (d *MessageDedupe) MarkMessage(worker WorkerID, sequence uint64, op CollectiveType, kind collectiveMessageKind, chunk uint16) bool {
	if d == nil {
		return true
	}
	key := dedupeKey{sequence: sequence, op: uint8(op), kind: uint8(kind), chunk: chunk}
	d.mu.Lock()
	defer d.mu.Unlock()
	bucket := d.seen[worker]
	if bucket == nil {
		bucket = make(map[dedupeKey]struct{})
		d.seen[worker] = bucket
	}
	if _, exists := bucket[key]; exists {
		return false
	}
	if len(bucket) >= d.maxSize {
		// Buang satu entri arbitrer untuk menjaga batas memori.
		for k := range bucket {
			delete(bucket, k)
			break
		}
	}
	bucket[key] = struct{}{}
	return true
}
