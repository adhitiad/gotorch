// Package main — uji batas dan keandalan run_bounded_inference (TASK_46
// T46.3): konkurensi, timeout/pembatalan, isolasi panic, truncasi output,
// rate limit per-pemanggil, dan penolakan workspace/antrean. Helper backend
// palsu dan server ada di runtime_inference_test.go.
package main

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/inference"
)

func TestRunBoundedInferenceConcurrencyBusyThenRelease(t *testing.T) {
	backend := newFakeInferenceBackend()
	backend.gate = make(chan struct{})
	server := inferenceTestServer(t, inferenceTestModels(t, backend, inference.ModelLimits{MaxInFlight: 4, MaxQueue: 4}),
		func(config *RuntimeToolsConfig) {
			config.Concurrency = ConcurrencyConfig{MaxInFlight: 1, MaxQueueDepth: 0}
			config.Quotas = QuotaConfig{MaxConcurrentCallsPerCaller: 1, MaxTotalConcurrentCalls: 1}
		})
	done := make(chan string, 1)
	go func() {
		text, isError := rawToolCall(server, operatorCtx(), "run_bounded_inference", `{"alias":"qwen-05b","prompt":"first"}`)
		if isError {
			done <- "error: " + text
			return
		}
		done <- text
	}()
	waitEntered(t, backend)
	text, isError := modernToolCall(t, server, operatorCtx(), "run_bounded_inference", `{"alias":"qwen-05b","prompt":"second"}`)
	if !isError || !strings.Contains(text, "admission denied") {
		t.Fatalf("concurrent second call must be admission-denied, got (%q, %v)", text, isError)
	}
	close(backend.gate)
	select {
	case first := <-done:
		if !strings.Contains(first, "generated: first") {
			t.Fatalf("first call must succeed after release, got %q", first)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("first call did not finish")
	}
	text, isError = modernToolCall(t, server, operatorCtx(), "run_bounded_inference", `{"alias":"qwen-05b","prompt":"third"}`)
	if isError {
		t.Fatalf("limiter slot must be released after completion: %s", text)
	}
}

func TestRunBoundedInferenceTimeoutCancelsAndCleansUp(t *testing.T) {
	backend := newFakeInferenceBackend()
	backend.delay = 10 * time.Second
	server := inferenceTestServer(t, inferenceTestModels(t, backend, defaultFakeLimits()),
		func(config *RuntimeToolsConfig) {
			config.Timeouts = TimeoutConfig{MCPRequestTimeout: 200 * time.Millisecond, InferenceTimeout: 200 * time.Millisecond}
		})
	started := time.Now()
	text, isError := modernToolCall(t, server, operatorCtx(), "run_bounded_inference", `{"alias":"qwen-05b","prompt":"slow"}`)
	elapsed := time.Since(started)
	if !isError || text != "inference timed out" {
		t.Fatalf("slow call must time out generically, got (%q, %v)", text, isError)
	}
	if elapsed > 5*time.Second {
		t.Fatalf("timeout must bound the call, took %v", elapsed)
	}
	if backend.callCount() != 1 {
		t.Fatalf("backend calls=%d, want 1", backend.callCount())
	}
	backend.delay = 0
	text, isError = modernToolCall(t, server, operatorCtx(), "run_bounded_inference", `{"alias":"qwen-05b","prompt":"again"}`)
	if isError {
		t.Fatalf("call after timeout must succeed (slots released): %s", text)
	}
}

func TestRunBoundedInferencePanicIsolated(t *testing.T) {
	backend := newFakeInferenceBackend()
	backend.panicNext = true
	models := inferenceTestModels(t, backend, defaultFakeLimits())
	server := inferenceTestServer(t, models, nil)
	text, isError := modernToolCall(t, server, operatorCtx(), "run_bounded_inference", `{"alias":"qwen-05b","prompt":"hi"}`)
	if !isError || text != "inference failed" {
		t.Fatalf("panic must map to generic failure, got (%q, %v)", text, isError)
	}
	if strings.Contains(text, "boom") || strings.Contains(text, "secret") {
		t.Fatalf("panic detail leaked into error: %q", text)
	}
	if !models.Ready("qwen-05b") {
		t.Fatal("runtime must remain ready after isolated backend panic")
	}
	text, isError = modernToolCall(t, server, operatorCtx(), "run_bounded_inference", `{"alias":"qwen-05b","prompt":"hi"}`)
	if isError {
		t.Fatalf("call after panic must succeed (cleanup): %s", text)
	}
}

func TestRunBoundedInferenceOutputTruncated(t *testing.T) {
	backend := newFakeInferenceBackend()
	backend.text = strings.Repeat("x", 100_000)
	backend.tokens = 999
	server := inferenceTestServer(t, inferenceTestModels(t, backend, defaultFakeLimits()), nil)
	text, isError := modernToolCall(t, server, operatorCtx(), "run_bounded_inference", `{"alias":"qwen-05b","prompt":"hi"}`)
	if isError {
		t.Fatalf("oversized output must be truncated, not failed: %s", text)
	}
	var result boundedInferenceResult
	if err := json.Unmarshal([]byte(text), &result); err != nil {
		t.Fatal(err)
	}
	if !result.Truncated || len(result.Output) > maxInferenceOutputBytes || result.TokensGenerated != 999 {
		t.Fatalf("unexpected truncation result: truncated=%v outputBytes=%d tokens=%d",
			result.Truncated, len(result.Output), result.TokensGenerated)
	}
}

func TestRunBoundedInferenceRateLimitPerCaller(t *testing.T) {
	backend := newFakeInferenceBackend()
	server := inferenceTestServer(t, inferenceTestModels(t, backend, defaultFakeLimits()),
		func(config *RuntimeToolsConfig) {
			config.Quotas.MaxCallsPerCallerPerMinute = 1
		})
	text, isError := modernToolCall(t, server, operatorCtx(), "run_bounded_inference", `{"alias":"qwen-05b","prompt":"one"}`)
	if isError {
		t.Fatalf("first call must succeed: %s", text)
	}
	text, isError = modernToolCall(t, server, operatorCtx(), "run_bounded_inference", `{"alias":"qwen-05b","prompt":"two"}`)
	if !isError || !strings.Contains(text, "admission denied") {
		t.Fatalf("second call in same minute must be rate-limited, got (%q, %v)", text, isError)
	}
	otherCtx := withRuntimeCaller(context.Background(), RuntimeCaller{Principal: "op-2", Roles: []string{"operator"}, Authenticated: true})
	text, isError = modernToolCall(t, server, otherCtx, "run_bounded_inference", `{"alias":"qwen-05b","prompt":"two"}`)
	if isError {
		t.Fatalf("rate limit is per-caller; other principal must succeed: %s", text)
	}
}

func TestRunBoundedInferenceWorkspaceAndQueueBusy(t *testing.T) {
	backend := newFakeInferenceBackend()
	backend.gate = make(chan struct{})
	workspaceServer := inferenceTestServer(t, inferenceTestModels(t, backend, inference.ModelLimits{
		MaxInFlight: 2, MaxQueue: 0, MemoryLimitBytes: 150, WorkspaceBytesPerRun: 100,
	}), func(config *RuntimeToolsConfig) {
		config.Quotas = QuotaConfig{MaxConcurrentCallsPerCaller: 10, MaxTotalConcurrentCalls: 10}
	})
	holdDone := make(chan string, 1)
	go func() {
		callText, callErr := rawToolCall(workspaceServer, operatorCtx(), "run_bounded_inference", `{"alias":"qwen-05b","prompt":"hold"}`)
		if callErr {
			holdDone <- "error: " + callText
			return
		}
		holdDone <- callText
	}()
	waitEntered(t, backend)
	text, isError := modernToolCall(t, workspaceServer, operatorCtx(), "run_bounded_inference", `{"alias":"qwen-05b","prompt":"hi"}`)
	if !isError || text != "model runtime busy" {
		t.Fatalf("workspace reservation failure must map to busy, got (%q, %v)", text, isError)
	}
	if backend.callCount() != 1 {
		t.Fatalf("workspace rejection must happen before backend Infer, calls=%d", backend.callCount())
	}
	close(backend.gate)
	select {
	case held := <-holdDone:
		if !strings.Contains(held, "generated: hold") {
			t.Fatalf("holding call must succeed after release, got %q", held)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("holding call did not finish")
	}

	gatedBackend := newFakeInferenceBackend()
	gatedBackend.gate = make(chan struct{})
	queueServer := inferenceTestServer(t, inferenceTestModels(t, gatedBackend, inference.ModelLimits{MaxInFlight: 1, MaxQueue: 0}),
		func(config *RuntimeToolsConfig) {
			config.Quotas = QuotaConfig{MaxConcurrentCallsPerCaller: 10, MaxTotalConcurrentCalls: 10}
		})
	done := make(chan string, 1)
	go func() {
		callText, callErr := rawToolCall(queueServer, operatorCtx(), "run_bounded_inference", `{"alias":"qwen-05b","prompt":"first"}`)
		if callErr {
			done <- "error: " + callText
			return
		}
		done <- callText
	}()
	waitEntered(t, gatedBackend)
	text, isError = modernToolCall(t, queueServer, operatorCtx(), "run_bounded_inference", `{"alias":"qwen-05b","prompt":"second"}`)
	if !isError || text != "model runtime busy" {
		t.Fatalf("full ModelRuntime queue must map to busy, got (%q, %v)", text, isError)
	}
	close(gatedBackend.gate)
	select {
	case first := <-done:
		if !strings.Contains(first, "generated: first") {
			t.Fatalf("first queued call must succeed after release, got %q", first)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("first call did not finish")
	}
}
