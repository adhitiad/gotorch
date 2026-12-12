package gateway

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type floodingChatBackend struct {
	emitErr  error
	accepted int
}

func (b *floodingChatBackend) Generate(ctx context.Context, prompt string, maxTokens int) (string, Usage, error) {
	return "", Usage{}, nil
}

func (b *floodingChatBackend) GenerateStream(ctx context.Context, prompt string, maxTokens int, emit func(string) error) (Usage, error) {
	chunk := strings.Repeat("x", 1024)
	for i := 0; i < 6000; i++ {
		if err := emit(chunk); err != nil {
			b.emitErr = err
			return Usage{}, err
		}
		b.accepted++
	}
	return Usage{}, nil
}

// Regresi C7a: stream worker tidak memiliki batas total respons
// sehingga backend/klien dapat memaksa penulisan tanpa batas.
func TestWorkerStreamResponseBounded(t *testing.T) {
	backend := &floodingChatBackend{}
	handler, err := NewWorkerHandler(WorkerHandlerConfig{Chat: backend})
	if err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest(http.MethodPost, "/worker/chat/stream", strings.NewReader(`{"prompt":"hi","max_tokens":10}`))
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, req)
	if backend.emitErr == nil {
		t.Fatal("emit never returned the response-too-large error; stream unbounded")
	}
	if backend.accepted >= 6000 {
		t.Fatalf("backend emitted all %d chunks without bound", backend.accepted)
	}
	if recorder.Body.Len() >= 5*1024*1024 {
		t.Fatalf("response body = %d bytes, want bounded near configured limit", recorder.Body.Len())
	}
}

type deadlineBlockingWriter struct {
	header      http.Header
	entered     chan struct{}
	release     chan struct{}
	enteredOnce sync.Once
	releaseOnce sync.Once
	deadlineSet atomic.Bool
}

func newDeadlineBlockingWriter() *deadlineBlockingWriter {
	return &deadlineBlockingWriter{
		header:  make(http.Header),
		entered: make(chan struct{}),
		release: make(chan struct{}),
	}
}

func (w *deadlineBlockingWriter) Header() http.Header        { return w.header }
func (w *deadlineBlockingWriter) WriteHeader(statusCode int) {}
func (w *deadlineBlockingWriter) Flush()                     {}

func (w *deadlineBlockingWriter) Write(p []byte) (int, error) {
	w.enteredOnce.Do(func() { close(w.entered) })
	<-w.release
	return 0, errors.New("write deadline exceeded")
}

func (w *deadlineBlockingWriter) SetWriteDeadline(t time.Time) error {
	w.deadlineSet.Store(true)
	w.releaseOnce.Do(func() { close(w.release) })
	return nil
}

type oneDeltaBackend struct{}

func (oneDeltaBackend) Generate(ctx context.Context, prompt string, maxTokens int) (string, Usage, error) {
	return "", Usage{}, nil
}

func (oneDeltaBackend) GenerateStream(ctx context.Context, prompt string, maxTokens int, emit func(string) error) (Usage, error) {
	return Usage{}, emit("hello")
}

// Regresi C7b: handler stream worker tidak memasang write deadline,
// sehingga klien yang berhenti membaca menahan handler dan backend
// selamanya di dalam Write.
func TestWorkerStreamWriteDeadlineUnblocksSlowClient(t *testing.T) {
	handler, err := NewWorkerHandler(WorkerHandlerConfig{Chat: oneDeltaBackend{}})
	if err != nil {
		t.Fatal(err)
	}
	writer := newDeadlineBlockingWriter()
	ctx, cancel := context.WithCancel(context.Background())
	req := httptest.NewRequest(http.MethodPost, "/worker/chat/stream", strings.NewReader(`{"prompt":"hi","max_tokens":10}`)).WithContext(ctx)
	done := make(chan struct{})
	go func() {
		handler.ServeHTTP(writer, req)
		close(done)
	}()
	select {
	case <-writer.entered:
	case <-time.After(2 * time.Second):
		t.Fatal("handler never attempted the first write")
	}
	cancel()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("handler hung on slow-client write after context cancel (no write deadline)")
	}
	if !writer.deadlineSet.Load() {
		t.Fatal("write deadline was never armed on the response writer")
	}
}
