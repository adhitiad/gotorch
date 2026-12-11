package observability

import (
	"bytes"
	"context"
	"errors"
	"strings"
	"testing"
	"time"
)

func TestCaptureProfileHeapAndGoroutine(t *testing.T) {
	var heap bytes.Buffer
	if err := CaptureProfile(context.Background(), ProfileKindHeap, 0, &heap); err != nil {
		t.Fatalf("heap: %v", err)
	}
	if heap.Len() == 0 {
		t.Fatal("heap profile kosong")
	}
	var stacks bytes.Buffer
	if err := CaptureProfile(context.Background(), ProfileKindGoroutine, 0, &stacks); err != nil {
		t.Fatalf("goroutine: %v", err)
	}
	if !strings.Contains(stacks.String(), "goroutine") {
		t.Fatalf("goroutine profile tidak berisi stack: %q", stacks.String()[:120])
	}
}

func TestCaptureProfileValidationAndCancel(t *testing.T) {
	var buf bytes.Buffer
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if err := CaptureProfile(nil, ProfileKindHeap, 0, &buf); err == nil {
		t.Fatal("ctx nil harus ditolak")
	}
	if err := CaptureProfile(context.Background(), ProfileKindHeap, 0, nil); err == nil {
		t.Fatal("writer nil harus ditolak")
	}
	if err := CaptureProfile(context.Background(), ProfileKind("magic"), 0, &buf); err == nil {
		t.Fatal("kind asing harus ditolak")
	}
	if err := CaptureProfile(context.Background(), ProfileKindCPU, 0, &buf); err == nil {
		t.Fatal("cpu seconds 0 harus ditolak")
	}
	if err := CaptureProfile(context.Background(), ProfileKindCPU, MaxCPUProfileSeconds+1, &buf); err == nil {
		t.Fatal("cpu seconds di atas batas harus ditolak")
	}
	ctx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(20*time.Millisecond, cancel)
	if err := CaptureProfile(ctx, ProfileKindCPU, 30, &buf); !errors.Is(err, context.Canceled) {
		t.Fatalf("cpu cancel err=%v want Canceled", err)
	}
}
