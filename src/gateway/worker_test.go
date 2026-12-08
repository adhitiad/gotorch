package gateway

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestHTTPWorkerExecutorRoundTrip(t *testing.T) {
	chat := &fakeChat{text: "worker-answer", usage: Usage{PromptTokens: 2, CompletionTokens: 3}}
	handler, err := NewWorkerHandler(WorkerHandlerConfig{Chat: chat, Embed: fakeEmbed{}, Token: "wtok"})
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(handler)
	defer ts.Close()

	executor, err := NewHTTPWorkerExecutor(ts.URL, "wtok", nil)
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	desc := goodDescriptor("worker-1")
	text, usage, err := executor.Chat(ctx, desc, "hi", 8, "sess-1")
	if err != nil || text != "worker-answer" || usage.TotalTokens != 5 {
		t.Fatalf("chat text=%q usage=%+v err=%v", text, usage, err)
	}
	var deltas []string
	usage, err = executor.ChatStream(ctx, desc, "hi", 8, "sess-1", func(d string) error {
		deltas = append(deltas, d)
		return nil
	})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	if len(deltas) == 0 || usage.CompletionTokens == 0 {
		t.Fatalf("stream deltas=%v usage=%+v", deltas, usage)
	}
	vectors, err := executor.Embed(ctx, desc, []string{"a", "bb"})
	if err != nil || len(vectors) != 2 {
		t.Fatalf("embed=%v err=%v", vectors, err)
	}

	wrongToken, err := NewHTTPWorkerExecutor(ts.URL, "salah", nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := wrongToken.Chat(ctx, desc, "hi", 8, ""); !errors.Is(err, ErrWorkerUnavailable) {
		t.Fatalf("token salah err=%v want worker unavailable", err)
	}
	if _, err := NewHTTPWorkerExecutor("ftp://x", "", nil); err == nil {
		t.Fatal("base URL non-http harus ditolak")
	}
}

func TestHTTPWorkerExecutorCorruptAndTruncated(t *testing.T) {
	ctx := context.Background()
	desc := goodDescriptor("worker-1")

	corrupt := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, "ini bukan json")
	}))
	defer corrupt.Close()
	executor, _ := NewHTTPWorkerExecutor(corrupt.URL, "", nil)
	if _, _, err := executor.Chat(ctx, desc, "hi", 8, ""); !errors.Is(err, ErrWorkerUnavailable) {
		t.Fatalf("corrupt err=%v want unavailable", err)
	}

	truncated := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"delta\":\"partial\"}\n\n")
	}))
	defer truncated.Close()
	executor2, _ := NewHTTPWorkerExecutor(truncated.URL, "", nil)
	var got []string
	_, err := executor2.ChatStream(ctx, desc, "hi", 8, "", func(d string) error { got = append(got, d); return nil })
	if !errors.Is(err, ErrWorkerUnavailable) {
		t.Fatalf("truncated err=%v want unavailable", err)
	}
	if len(got) != 1 || got[0] != "partial" {
		t.Fatalf("deltas sebelum truncasi=%v", got)
	}

	// Handler tanpa backend embed menjawab 501 terstruktur.
	handler, err := NewWorkerHandler(WorkerHandlerConfig{Chat: &fakeChat{}})
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(handler)
	defer ts.Close()
	executor3, _ := NewHTTPWorkerExecutor(ts.URL, "", nil)
	if _, err := executor3.Embed(ctx, desc, []string{"x"}); !errors.Is(err, ErrWorkerUnavailable) {
		t.Fatalf("embed unsupported err=%v", err)
	}
	// Method salah pada handler worker.
	resp, err := http.Post(ts.URL+"/worker/chat", "application/json", strings.NewReader(`{"prompt":"x","max_tokens":1,"bogus":true}`))
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != 400 {
		t.Fatalf("field tak dikenal status=%d want 400", resp.StatusCode)
	}
}

func TestRouterMetricsAndDiagnostics(t *testing.T) {
	worker := newFakeWorkerExec()
	fx := newRouterFixture(t, RouterConfig{
		Policy:    PolicyWorkersOnly,
		Executors: map[string]WorkerExecutor{"worker-1": worker},
	})
	fx.registerWorker(t, "worker-1", nil)
	ctx := context.Background()

	if _, err := fx.router.Execute(ctx, chatReq("one")); err != nil {
		t.Fatal(err)
	}
	streamReq := chatReq("two")
	streamReq.Emit = func(string) error { return nil }
	if _, err := fx.router.Execute(ctx, streamReq); err != nil {
		t.Fatal(err)
	}
	worker.failChat.Store(1)
	if _, err := fx.router.Execute(ctx, chatReq("three")); err == nil {
		t.Fatal("job ketiga harus gagal")
	}

	metrics := fx.router.Metrics()
	if metrics.WorkerPicks != 3 || metrics.Completed != 2 || metrics.Failed != 1 || metrics.Pending != 0 {
		t.Fatalf("metrics=%+v", metrics)
	}
	var found *WorkerMetrics
	for i := range metrics.Workers {
		if metrics.Workers[i].WorkerID == "worker-1" {
			found = &metrics.Workers[i]
		}
	}
	if found == nil {
		t.Fatal("worker metrics tidak ada")
	}
	// fakeWorkerExec: chat usage completion=2, stream usage completion=1.
	if found.Completed != 2 || found.Failed != 1 || found.Tokens != 3 {
		t.Fatalf("worker metrics=%+v", found)
	}
	if found.FirstTokenSamples != 1 {
		t.Fatalf("first token samples=%d want 1", found.FirstTokenSamples)
	}
	if found.QueueWaitSamples != 3 {
		t.Fatalf("queue wait samples=%d want 3", found.QueueWaitSamples)
	}
	if found.PeakConcurrent != 1 {
		t.Fatalf("peak=%d want 1", found.PeakConcurrent)
	}

	// Diagnostics HTTP memuat router + workers tanpa payload.
	srv, err := NewServer([]Model{{ID: "demo-model", Chat: &fakeChat{}}}, Config{Router: fx.router})
	if err != nil {
		t.Fatal(err)
	}
	rec := doRequest(t, srv.Handler(), "GET", "/diagnostics", "", nil)
	if rec.Code != 200 {
		t.Fatalf("diagnostics=%d %s", rec.Code, rec.Body.String())
	}
	body := rec.Body.String()
	for _, want := range []string{`"router"`, `"workers"`, `"worker-1"`, `"tokens"`} {
		if !strings.Contains(body, want) {
			t.Fatalf("diagnostics kurang %s:\n%s", want, body)
		}
	}
}
