// Package main — uji kualifikasi T46.5: batas tepat resource, disconnect
// klien HTTP, shutdown yang menguras panggilan berjalan, pembatalan konteks,
// dan kebocoran lifecycle/limiter. Helper backend palsu dan server ada di
// runtime_inference_test.go dan runtime_auth_test.go.
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"testing"
	"time"
)

func TestMCPInferenceBoundaryValues(t *testing.T) {
	backend := newFakeInferenceBackend()
	server := inferenceTestServer(t, inferenceTestModels(t, backend, defaultFakeLimits()), nil)
	// Prompt tepat di batas policy (16 byte) harus diterima.
	text, isError := modernToolCall(t, server, operatorCtx(), "run_bounded_inference",
		fmt.Sprintf(`{"alias":"qwen-05b","prompt":%q,"max_output_tokens":1}`, strings.Repeat("a", 16)))
	if isError {
		t.Fatalf("prompt at byte limit with 1 output token must succeed: %s", text)
	}
	var result boundedInferenceResult
	if err := json.Unmarshal([]byte(text), &result); err != nil {
		t.Fatal(err)
	}
	if result.MaxOutputTokens != 1 || result.TokensGenerated != 1 {
		t.Fatalf("boundary token request not honored: %+v", result)
	}
	// Token tepat di cap policy (16) harus diterima.
	text, isError = modernToolCall(t, server, operatorCtx(), "run_bounded_inference",
		`{"alias":"qwen-05b","prompt":"hi","max_output_tokens":16}`)
	if isError {
		t.Fatalf("max_output_tokens at policy cap must succeed: %s", text)
	}
}

func TestMCPInferenceMaxAliasBoundary(t *testing.T) {
	longAlias := strings.Repeat("a", MaxAliasBytes)
	backend := newFakeInferenceBackend()
	models := NewBoundedInferenceModels()
	models.Add(longAlias, makeFakeRuntime(t, backend, defaultFakeLimits()))
	server := inferenceTestServer(t, models, func(config *RuntimeToolsConfig) {
		config.ModelAliases = []ModelAlias{{Alias: longAlias, ModelName: "qwen-a", Revision: "abc123"}}
	})
	args, _ := json.Marshal(map[string]any{"alias": longAlias, "prompt": "hi"})
	text, isError := modernToolCall(t, server, operatorCtx(), "run_bounded_inference", string(args))
	if isError {
		t.Fatalf("64-byte allowlisted alias at boundary must succeed: %s", text)
	}
	tooLong := strings.Repeat("a", MaxAliasBytes+1)
	args, _ = json.Marshal(map[string]any{"alias": tooLong, "prompt": "hi"})
	text, isError = modernToolCall(t, server, operatorCtx(), "run_bounded_inference", string(args))
	if !isError || text != runtimeToolDeniedMessage {
		t.Fatalf("65-byte alias must be denied generically: (%q, %v)", text, isError)
	}
}

func TestMCPInferencePrecancelledContext(t *testing.T) {
	backend := newFakeInferenceBackend()
	server := inferenceTestServer(t, inferenceTestModels(t, backend, defaultFakeLimits()), nil)
	ctx, cancel := context.WithCancel(operatorCtx())
	cancel()
	text, isError := rawToolCall(server, ctx, "run_bounded_inference", `{"alias":"qwen-05b","prompt":"hi"}`)
	if !isError || text != "inference cancelled" {
		t.Fatalf("pre-cancelled context must map to cancelled, got (%q, %v)", text, isError)
	}
	if backend.callCount() != 0 {
		t.Fatalf("cancelled call must not reach backend, calls=%d", backend.callCount())
	}
}

func TestMCPInferenceRepeatedCallsNoLeak(t *testing.T) {
	backend := newFakeInferenceBackend()
	models := inferenceTestModels(t, backend, defaultFakeLimits())
	server := inferenceTestServer(t, models, nil)
	before := runtime.NumGoroutine()
	for i := 0; i < 20; i++ {
		text, isError := modernToolCall(t, server, operatorCtx(), "run_bounded_inference", `{"alias":"qwen-05b","prompt":"hi"}`)
		if isError {
			t.Fatalf("repeated call %d failed: %s", i, text)
		}
	}
	stats := models.get("qwen-05b").Stats()
	if stats.InFlight != 0 || stats.Queued != 0 || stats.ReservedWS != 0 || stats.Completed != 20 || stats.Failed != 0 {
		t.Fatalf("runtime stats must be clean after repeated calls: %+v", stats)
	}
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if runtime.NumGoroutine() <= before+2 {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("goroutines leaked: before=%d after=%d", before, runtime.NumGoroutine())
}

func TestBoundedInferenceModelsShutdownDrains(t *testing.T) {
	backend := newFakeInferenceBackend()
	backend.gate = make(chan struct{})
	models := inferenceTestModels(t, backend, defaultFakeLimits())
	server := inferenceTestServer(t, models, nil)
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
	closeDone := make(chan error, 1)
	go func() { closeDone <- models.Close(context.Background()) }()
	select {
	case err := <-closeDone:
		t.Fatalf("Close must drain in-flight call first, returned early: %v", err)
	case <-time.After(200 * time.Millisecond):
	}
	close(backend.gate)
	select {
	case first := <-done:
		if !strings.Contains(first, "generated: first") {
			t.Fatalf("in-flight call must complete during shutdown, got %q", first)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("in-flight call did not finish")
	}
	select {
	case err := <-closeDone:
		if err != nil {
			t.Fatalf("Close after drain: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Close did not finish after drain")
	}
	if models.Ready("qwen-05b") {
		t.Fatal("runtime must not be ready after Close")
	}
	if err := models.Close(context.Background()); err != nil {
		t.Fatalf("second Close must be idempotent: %v", err)
	}
	text, isError := modernToolCall(t, server, operatorCtx(), "run_bounded_inference", `{"alias":"qwen-05b","prompt":"hi"}`)
	if !isError || text != runtimeToolDeniedMessage {
		t.Fatalf("call after shutdown must be denied, got (%q, %v)", text, isError)
	}
}

func TestInferenceCallerLimiterBoundedAndWindowReset(t *testing.T) {
	policy := inferenceTestPolicy(t, func(config *RuntimeToolsConfig) {
		config.Quotas = QuotaConfig{MaxCallsPerCallerPerMinute: 1, MaxConcurrentCallsPerCaller: 10, MaxTotalConcurrentCalls: 10}
	})
	limiter := newInferenceCallerLimiter(policy)
	release, ok := limiter.acquire("p1")
	if !ok {
		t.Fatal("first acquire must succeed")
	}
	release()
	release() // idempoten: rilis kedua tidak menghitung negatif.
	if _, ok := limiter.acquire("p1"); ok {
		t.Fatal("second call in same minute window must be denied")
	}
	limiter.mu.Lock()
	limiter.states["p1"].windowStart = time.Now().Add(-2 * time.Minute)
	limiter.mu.Unlock()
	release, ok = limiter.acquire("p1")
	if !ok {
		t.Fatal("acquire after window expiry must succeed")
	}
	release()
	if limiter.total != 0 {
		t.Fatalf("double release corrupted total: %d", limiter.total)
	}
	// Peta principal terbatas: pengisian sampai batas lalu principal baru
	// ditolak fail-closed (tidak ada pertumbuhan tak terbatas).
	for i := 0; i < maxTrackedCallers-1; i++ {
		release, ok := limiter.acquire(fmt.Sprintf("p-%d", i))
		if !ok {
			t.Fatalf("acquire fill %d must succeed", i)
		}
		release()
	}
	if _, ok := limiter.acquire("overflow-principal"); ok {
		t.Fatal("new principal beyond tracked cap must be denied fail-closed")
	}
	limiter.mu.Lock()
	tracked := len(limiter.states)
	limiter.mu.Unlock()
	if tracked > maxTrackedCallers {
		t.Fatalf("tracked principals %d exceed cap %d", tracked, maxTrackedCallers)
	}
}

// doHTTPToolCall adalah pemanggilan HTTP tanpa t.Fatal agar aman dipakai
// dari goroutine uji disconnect.
func doHTTPToolCall(ctx context.Context, url string, bearer string, tool string, args string) (int, string, bool, error) {
	body := fmt.Sprintf(
		`{"jsonrpc":"2.0","id":"h1","method":"tools/call","params":{"_meta":{%q:%q,%q:{}},"name":%q,"arguments":%s}}`,
		metaProtocolVersionKey, modernProtocol, metaClientCapabilitiesKey, tool, args)
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, url, strings.NewReader(body))
	if err != nil {
		return 0, "", true, err
	}
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set("Accept", "application/json")
	request.Header.Set("MCP-Protocol-Version", modernProtocol)
	request.Header.Set("Mcp-Method", "tools/call")
	request.Header.Set("Mcp-Name", tool)
	request.Header.Set("Authorization", "Bearer "+bearer)
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		return 0, "", true, err
	}
	defer response.Body.Close()
	data, err := io.ReadAll(io.LimitReader(response.Body, 1<<20))
	if err != nil {
		return response.StatusCode, "", true, err
	}
	if response.StatusCode != http.StatusOK {
		return response.StatusCode, string(data), true, nil
	}
	var parsed rpcTestResponse
	if err := json.Unmarshal(data, &parsed); err != nil {
		return response.StatusCode, "", true, err
	}
	var result struct {
		Content []struct {
			Text string `json:"text"`
		} `json:"content"`
		IsError bool `json:"isError"`
	}
	if err := json.Unmarshal(parsed.Result, &result); err != nil || len(result.Content) == 0 {
		return response.StatusCode, "", true, fmt.Errorf("bad tool result")
	}
	return response.StatusCode, result.Content[0].Text, result.IsError, nil
}

func qualificationHTTPServer(t *testing.T, backend *fakeInferenceBackend) string {
	t.Helper()
	t.Setenv("GOTORCH_MCP_TEST_OP_TOKEN", "op-secret-token-value")
	policy := inferenceTestPolicy(t, withAuthPrincipals)
	models := NewBoundedInferenceModels()
	models.Add("qwen-05b", makeFakeRuntime(t, backend, defaultFakeLimits()))
	source := &RegistryRuntimeSource{Policy: policy, Registry: runtimeTestRegistry(t), ReadyFn: models.Ready}
	server := NewServerWithRuntimeModels(testCatalog(t), policy, source, models)
	server.SetRuntimePrincipals(resolveRuntimePrincipals(policy))
	handler, err := server.StreamableHTTPHandler(HTTPOptions{Token: "transport-secret"})
	if err != nil {
		t.Fatal(err)
	}
	httpServer := httptest.NewServer(handler)
	t.Cleanup(httpServer.Close)
	return httpServer.URL + "/mcp"
}

func TestMCPInferenceHTTPClientDisconnectCleansUp(t *testing.T) {
	backend := newFakeInferenceBackend()
	backend.gate = make(chan struct{})
	url := qualificationHTTPServer(t, backend)
	requestCtx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() {
		_, _, _, err := doHTTPToolCall(requestCtx, url, "op-secret-token-value", "run_bounded_inference",
			`{"alias":"qwen-05b","prompt":"slow"}`)
		done <- err
	}()
	waitEntered(t, backend)
	cancel()
	select {
	case err := <-done:
		if err == nil {
			t.Fatal("client disconnect must abort the HTTP call with an error")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("client call did not abort after disconnect")
	}
	close(backend.gate)
	// Slot limiter dan runtime harus terlepas: panggilan HTTP berikutnya
	// (dengan percobaan ulang singkat untuk goroutine handler selesai)
	// berhasil, dan statistik runtime kembali bersih.
	deadline := time.Now().Add(5 * time.Second)
	for {
		_, text, isError, err := doHTTPToolCall(context.Background(), url, "op-secret-token-value",
			"run_bounded_inference", `{"alias":"qwen-05b","prompt":"again"}`)
		if err == nil && !isError && strings.Contains(text, "generated: again") {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("call after disconnect must succeed once cleanup finishes, last text=%q err=%v", text, err)
		}
		time.Sleep(25 * time.Millisecond)
	}
}
