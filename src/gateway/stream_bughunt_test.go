package gateway

import (
	"net/http"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// blockingWriteRecorder adalah http.ResponseWriter yang penulisan
// pertamanya terblokir sampai release ditutup, dan mencatat jumlah
// penulisan konkuren maksimum yang teramati.
type blockingWriteRecorder struct {
	header  http.Header
	entered chan struct{}
	release chan struct{}
	once    sync.Once
	current atomic.Int32
	maxSeen atomic.Int32
}

func newBlockingWriteRecorder() *blockingWriteRecorder {
	return &blockingWriteRecorder{
		header:  make(http.Header),
		entered: make(chan struct{}),
		release: make(chan struct{}),
	}
}

func (r *blockingWriteRecorder) Header() http.Header        { return r.header }
func (r *blockingWriteRecorder) WriteHeader(statusCode int) {}
func (r *blockingWriteRecorder) Flush()                     {}

func (r *blockingWriteRecorder) Write(p []byte) (int, error) {
	cur := r.current.Add(1)
	for {
		old := r.maxSeen.Load()
		if cur <= old || r.maxSeen.CompareAndSwap(old, cur) {
			break
		}
	}
	defer r.current.Add(-1)
	r.once.Do(func() {
		close(r.entered)
		<-r.release
	})
	return len(p), nil
}

// Regresi C8: event error SSE ditulis tanpa memegang sseWriter.mu
// sementara goroutine emit yang ditinggalkan relay stream router
// masih berada di dalam write yang terblokir memegang mu — dua
// penulisan konkuren pada ResponseWriter yang sama.
func TestSSEWriterErrorEventSerializesWithInflightEmit(t *testing.T) {
	recorder := newBlockingWriteRecorder()
	sw := &sseWriter{w: recorder, flusher: recorder}

	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		_ = sw.writeEvent("", map[string]string{"chunk": "first"})
	}()
	<-recorder.entered

	// Penulisan kedua (jalur error) dimulai saat yang pertama masih
	// terblokir di dalam Write.
	secondDone := make(chan error, 1)
	go func() {
		secondDone <- sw.writeEvent("error", map[string]string{"error": "boom"})
	}()
	// Beri kesempatan penulisan kedua mencapai ResponseWriter bila
	// memang tidak terserialisasi, lalu lepas yang pertama.
	time.Sleep(100 * time.Millisecond)
	close(recorder.release)
	wg.Wait()
	if err := <-secondDone; err != nil {
		t.Fatalf("second writeEvent: %v", err)
	}
	if got := recorder.maxSeen.Load(); got != 1 {
		t.Fatalf("concurrent ResponseWriter writes reached %d, want serialized 1", got)
	}
}
