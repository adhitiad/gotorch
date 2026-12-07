package serving

import (
	"bufio"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

type fakeStreamInfer struct{}

func (fakeStreamInfer) Infer(context.Context, any) (any, error) { return "non-stream", nil }

func (fakeStreamInfer) InferStream(ctx context.Context, _ any, emit func(any) error) error {
	for _, value := range []string{"a", "b", "c"} {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := emit(value); err != nil {
			return err
		}
	}
	return nil
}

func TestServerStreaming(t *testing.T) {
	srv, err := New(Config{}, ModelInfo{ModelID: "m", Version: "v1", Ready: true}, fakeStreamInfer{})
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp, err := http.Post(ts.URL+"/v1/infer/stream", "application/json", strings.NewReader(`{"input":"x"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); ct != "application/x-ndjson" {
		t.Fatalf("content type = %q", ct)
	}
	var outputs []string
	done := false
	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		var event streamEvent
		if err := json.Unmarshal(scanner.Bytes(), &event); err != nil {
			t.Fatalf("event %q: %v", scanner.Text(), err)
		}
		if event.Done {
			done = true
			continue
		}
		if event.Output != nil {
			outputs = append(outputs, event.Output.(string))
		}
	}
	if err := scanner.Err(); err != nil {
		t.Fatal(err)
	}
	if len(outputs) != 3 || outputs[0] != "a" || outputs[1] != "b" || outputs[2] != "c" {
		t.Fatalf("outputs = %v", outputs)
	}
	if !done {
		t.Fatal("missing done event")
	}
}

func TestServerStreamingNotImplemented(t *testing.T) {
	srv, err := New(Config{}, ModelInfo{ModelID: "m", Version: "v1", Ready: true}, fakeInfer{})
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()
	resp, err := http.Post(ts.URL+"/v1/infer/stream", "application/json", strings.NewReader(`{"input":"x"}`))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusNotImplemented {
		t.Fatalf("status = %d", resp.StatusCode)
	}
}

type blockingStream struct {
	started chan struct{}
	done    chan struct{}
}

func (b *blockingStream) Infer(context.Context, any) (any, error) { return nil, nil }

func (b *blockingStream) InferStream(ctx context.Context, _ any, _ func(any) error) error {
	close(b.started)
	<-ctx.Done()
	close(b.done)
	return ctx.Err()
}

func TestServerStreamingDisconnectCancels(t *testing.T) {
	stream := &blockingStream{started: make(chan struct{}), done: make(chan struct{})}
	srv, err := New(Config{}, ModelInfo{ModelID: "m", Version: "v1", Ready: true}, stream)
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	ctx, cancel := context.WithCancel(context.Background())
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, ts.URL+"/v1/infer/stream", strings.NewReader(`{"input":"x"}`))
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	select {
	case <-stream.started:
	case <-time.After(2 * time.Second):
		t.Fatal("stream did not start")
	}
	cancel()
	select {
	case <-stream.done:
	case <-time.After(2 * time.Second):
		t.Fatal("stream did not observe cancellation")
	}
}
