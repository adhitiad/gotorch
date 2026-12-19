package cabi

import (
	"fmt"
	"sync"

	"github.com/adhitiad/gotorch/src/tensor"
)

// handleTable mengelola umur objek Go di balik handle opaque: *tensor.Tensor,
// *graphState, atau *graphValue. Mutex tunggal membuat tabel aman untuk
// panggilan konkuren dari banyak thread (ADR-0024 keputusan 5). Handle 0
// tidak pernah dialokasikan (sentinel null).
type handleTable struct {
	mu      sync.Mutex
	next    uint64
	entries map[uint64]any
}

var handles = &handleTable{next: 1, entries: make(map[uint64]any)}

func (h *handleTable) add(obj any) uint64 {
	h.mu.Lock()
	defer h.mu.Unlock()
	id := h.next
	h.next++
	h.entries[id] = obj
	return id
}

func (h *handleTable) get(id uint64) (any, bool) {
	h.mu.Lock()
	defer h.mu.Unlock()
	obj, ok := h.entries[id]
	return obj, ok
}

func (h *handleTable) remove(id uint64) (any, bool) {
	h.mu.Lock()
	defer h.mu.Unlock()
	obj, ok := h.entries[id]
	if !ok {
		return nil, false
	}
	delete(h.entries, id)
	return obj, true
}

// getTensor mengembalikan tensor di balik handle (bukan graph/value).
func getTensor(id uint64) (*tensor.Tensor, bool) {
	obj, ok := handles.get(id)
	if !ok {
		return nil, false
	}
	t, ok := obj.(*tensor.Tensor)
	return t, ok
}

// lastError menyimpan pesan error proses-wide yang dapat diambil melalui
// LastErrorSnapshot; shim menyalinnya ke buffer milik pemanggil C.
var lastError = struct {
	mu  sync.Mutex
	msg string
}{}

// SetLastError mencatat pesan error ABI terakhir.
func SetLastError(format string, args ...any) {
	lastError.mu.Lock()
	defer lastError.mu.Unlock()
	lastError.msg = fmt.Sprintf(format, args...)
}

// RecordPanic mengubah nilai recover menjadi pesan error GT_ERR_PANIC.
func RecordPanic(v any) {
	SetLastError("panic crossing ABI boundary: %v", v)
}

// LastErrorSnapshot mengembalikan salinan pesan error terakhir (aman
// konkuren; hasil adalah snapshot, bukan alias state internal).
func LastErrorSnapshot() string {
	lastError.mu.Lock()
	defer lastError.mu.Unlock()
	return lastError.msg
}

func clearLastError() {
	lastError.mu.Lock()
	defer lastError.mu.Unlock()
	lastError.msg = ""
}
