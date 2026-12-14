// Package main — uji TASK_47 T47.2: ringkasan run inferensi metadata-only
// (get_inference_run_summary) dan event audit caller-scoped
// (list_runtime_events). Inti keamanan yang dibuktikan: tidak ada oracle
// lintas principal, tidak ada konten prompt/output pada ringkasan maupun
// event, retensi dan paginasi terbatas.
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/observability"
)

const (
	canaryPrompt    = "canary-prompt-secret-xyz"
	canaryOutput    = "canary-output-secret-xyz"
	canaryPathLike  = "C:\\canary\\secret\\model.gguf"
	canaryTokenLike = "sk-canarytokensecret123456"
)

func t472Mutate(config *RuntimeToolsConfig) {
	config.ToolPolicies = append(config.ToolPolicies,
		ToolPolicy{Name: "get_runtime_health", Enabled: true, AuthorizedRoles: []string{"operator"}},
		ToolPolicy{Name: "get_runtime_metrics", Enabled: true, AuthorizedRoles: []string{"operator"}},
		ToolPolicy{Name: "get_inference_run_summary", Enabled: true, AuthorizedRoles: []string{"operator"}},
		ToolPolicy{Name: "list_runtime_events", Enabled: true, AuthorizedRoles: []string{"operator"}},
	)
	// Prompt canary muat dalam batas input test ini.
	for i := range config.ToolPolicies {
		if config.ToolPolicies[i].Name == "run_bounded_inference" {
			config.ToolPolicies[i].MaxInputBytes = 4096
		}
	}
}

func t472Server(t *testing.T, backend *fakeInferenceBackend) *Server {
	t.Helper()
	if backend == nil {
		backend = newFakeInferenceBackend()
	}
	server := inferenceTestServer(t, inferenceTestModels(t, backend, defaultFakeLimits()), t472Mutate)
	// Wiring audit produksi (tee ring + sink buang) agar event tercatat.
	logger, err := observability.NewLogger(multiLogSink{sinks: []observability.LogSink{
		&observability.JSONSink{Writer: io.Discard},
		server.AuditRing(),
	}}, observability.LevelInfo)
	if err != nil {
		t.Fatalf("audit logger: %v", err)
	}
	server.SetRuntimeAuditLogger(logger)
	return server
}

func otherOperatorCtx() context.Context {
	return withRuntimeCaller(context.Background(), RuntimeCaller{Principal: "op-2", Roles: []string{"operator"}, Authenticated: true})
}

func decodeRunSummary(t *testing.T, text string) inferenceRunSummaryProjection {
	t.Helper()
	var projection inferenceRunSummaryProjection
	if err := json.Unmarshal([]byte(text), &projection); err != nil {
		t.Fatalf("unmarshal run summary: %v (%s)", err, text)
	}
	return projection
}

func decodeEvents(t *testing.T, text string) runtimeEventsResult {
	t.Helper()
	var result runtimeEventsResult
	if err := json.Unmarshal([]byte(text), &result); err != nil {
		t.Fatalf("unmarshal events result: %v (%s)", err, text)
	}
	return result
}

func assertNoCanary(t *testing.T, surface, text string) {
	t.Helper()
	for _, canary := range []string{canaryPrompt, canaryOutput, canaryPathLike, canaryTokenLike, "generated:"} {
		if strings.Contains(text, canary) {
			t.Fatalf("%s leaks canary %q: %s", surface, canary, text)
		}
	}
}

func runInferenceViaMCP(t *testing.T, server *Server, ctx context.Context) boundedInferenceResult {
	t.Helper()
	args := fmt.Sprintf(`{"alias":"qwen-05b","prompt":%q}`, canaryPrompt)
	text, isError := modernToolCall(t, server, ctx, "run_bounded_inference", args)
	if isError {
		t.Fatalf("run_bounded_inference failed: %s", text)
	}
	var result boundedInferenceResult
	if err := json.Unmarshal([]byte(text), &result); err != nil {
		t.Fatalf("unmarshal bounded inference result: %v (%s)", err, text)
	}
	return result
}

func TestGetInferenceRunSummaryOwnerSuccess(t *testing.T) {
	backend := newFakeInferenceBackend()
	backend.text = canaryOutput
	server := t472Server(t, backend)

	result := runInferenceViaMCP(t, server, operatorCtx())
	if !validRunID(result.RunID) {
		t.Fatalf("run response run_id = %q, want 32-char lowercase hex non-zero", result.RunID)
	}

	args := fmt.Sprintf(`{"run_id":%q}`, result.RunID)
	text, isError := modernToolCall(t, server, operatorCtx(), "get_inference_run_summary", args)
	if isError {
		t.Fatalf("get_inference_run_summary failed: %s", text)
	}
	assertNoCanary(t, "run summary", text)
	summary := decodeRunSummary(t, text)
	if summary.RunID != result.RunID || summary.Alias != "qwen-05b" || summary.ModelName != "qwen-a" || summary.Revision != "abc123" {
		t.Fatalf("summary identity = %+v", summary)
	}
	if summary.Backend != "fake-backend" || summary.FinishReason != "completed" || summary.ErrorCategory != "" {
		t.Fatalf("summary backend/finish/category = %q/%q/%q", summary.Backend, summary.FinishReason, summary.ErrorCategory)
	}
	if summary.TokensGenerated == nil || *summary.TokensGenerated != 16 {
		t.Fatalf("summary tokens = %v, want 16 (policy cap via fake backend)", summary.TokensGenerated)
	}
	if summary.MaxOutputTokens != 16 || summary.StartedAt.IsZero() || summary.EndedAt.Before(summary.StartedAt) {
		t.Fatalf("summary timing = %+v", summary)
	}
	// Principal pemilik tidak pernah diproyeksikan.
	if strings.Contains(text, "op-1") {
		t.Fatalf("run summary leaks principal: %s", text)
	}
}

func TestGetInferenceRunSummaryCrossCallerNoOracle(t *testing.T) {
	backend := newFakeInferenceBackend()
	backend.text = canaryOutput
	server := t472Server(t, backend)
	result := runInferenceViaMCP(t, server, operatorCtx())
	args := fmt.Sprintf(`{"run_id":%q}`, result.RunID)

	cases := []struct {
		name string
		ctx  context.Context
		args string
	}{
		{"other operator principal", otherOperatorCtx(), args},
		{"viewer role", viewerCtx(), args},
		{"unauthenticated", context.Background(), args},
		{"unknown valid-format id", operatorCtx(), `{"run_id":"11111111111111111111111111111111"}`},
		{"invalid format short", operatorCtx(), `{"run_id":"abc"}`},
		{"invalid format uppercase", operatorCtx(), `{"run_id":"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"}`},
		{"invalid format all zero", operatorCtx(), `{"run_id":"00000000000000000000000000000000"}`},
		{"missing run_id", operatorCtx(), `{}`},
	}
	for _, tc := range cases {
		text, isError := modernToolCall(t, server, tc.ctx, "get_inference_run_summary", tc.args)
		if !isError || text != runtimeToolDeniedMessage {
			t.Fatalf("%s = (%q, %v), want identical generic denial", tc.name, text, isError)
		}
	}
	// Argumen tak dikenal tetap ditolak skema ketat sebelum lookup.
	text, isError := modernToolCall(t, server, operatorCtx(), "get_inference_run_summary",
		fmt.Sprintf(`{"run_id":%q,"trace_id":"00000000000000000000000000000001"}`, result.RunID))
	if !isError || !strings.HasPrefix(text, "invalid arguments:") {
		t.Fatalf("trace_id argument bypass = (%q, %v), want invalid arguments", text, isError)
	}
}

func TestInferenceRunFailureRecordedMetadataOnly(t *testing.T) {
	backend := newFakeInferenceBackend()
	backend.panicNext = true
	server := t472Server(t, backend)

	args := fmt.Sprintf(`{"alias":"qwen-05b","prompt":%q}`, canaryPrompt)
	text, isError := modernToolCall(t, server, operatorCtx(), "run_bounded_inference", args)
	if !isError || text != "inference failed" {
		t.Fatalf("panic run = (%q, %v), want generic inference failed", text, isError)
	}
	assertNoCanary(t, "panic error response", text)
	if server.runStore == nil || server.runStore.len() != 1 {
		t.Fatalf("run store len = %v, want 1 recorded failed run", server.runStore.len())
	}
	server.runStore.mu.Lock()
	var record *runtimeRunRecord
	for _, candidate := range server.runStore.byID {
		record = candidate
	}
	server.runStore.mu.Unlock()
	if record == nil {
		t.Fatal("no run record stored")
	}
	if record.FinishReason != "error" || record.ErrorCategory != observability.ErrorCategoryInternal {
		t.Fatalf("failed record finish/category = %q/%q", record.FinishReason, record.ErrorCategory)
	}
	if record.TokensGenerated != nil {
		t.Fatalf("failed record tokens = %v, want omitted (unavailable)", *record.TokensGenerated)
	}
	if record.Principal != "op-1" {
		t.Fatalf("failed record principal internal = %q", record.Principal)
	}
}

func TestInferenceRunTimeoutRecorded(t *testing.T) {
	backend := newFakeInferenceBackend()
	backend.delay = 5 * time.Second
	server := inferenceTestServer(t, inferenceTestModels(t, backend, defaultFakeLimits()), func(config *RuntimeToolsConfig) {
		t472Mutate(config)
		config.Timeouts.InferenceTimeout = 150 * time.Millisecond
		config.Timeouts.MCPRequestTimeout = 10 * time.Second
	})

	args := fmt.Sprintf(`{"alias":"qwen-05b","prompt":%q}`, canaryPrompt)
	text, isError := modernToolCall(t, server, operatorCtx(), "run_bounded_inference", args)
	if !isError || text != "inference timed out" {
		t.Fatalf("timeout run = (%q, %v), want inference timed out", text, isError)
	}
	if server.runStore.len() != 1 {
		t.Fatalf("run store len = %d, want 1", server.runStore.len())
	}
	server.runStore.mu.Lock()
	var record *runtimeRunRecord
	for _, candidate := range server.runStore.byID {
		record = candidate
	}
	server.runStore.mu.Unlock()
	if record.FinishReason != "timeout" || record.ErrorCategory != observability.ErrorCategoryDeadlineExceeded {
		t.Fatalf("timeout record finish/category = %q/%q", record.FinishReason, record.ErrorCategory)
	}
}

func TestRuntimeRunStoreBoundsAndExpiry(t *testing.T) {
	store := newRuntimeRunStore(2, time.Minute)
	principal := "op-1"
	makeRecord := func(id string, started time.Time) *runtimeRunRecord {
		return &runtimeRunRecord{
			RunID: id, Principal: principal, Alias: "qwen-05b",
			StartedAt: started, EndedAt: started, FinishReason: "completed",
		}
	}
	id1 := "11111111111111111111111111111111"
	id2 := "22222222222222222222222222222222"
	id3 := "33333333333333333333333333333333"
	now := time.Now()
	store.insert(makeRecord(id1, now))
	store.insert(makeRecord(id2, now))
	store.insert(makeRecord(id3, now))
	if store.lookup(principal, id1) != nil {
		t.Fatal("oldest run must be evicted at capacity")
	}
	if store.lookup(principal, id3) == nil {
		t.Fatal("newest run must be retained")
	}
	if store.lookup("op-2", id3) != nil {
		t.Fatal("cross-principal lookup must miss")
	}
	// Kedaluwarsa malas: record tua tak terlihat sesudah sweep saat lookup.
	expired := newRuntimeRunStore(4, time.Minute)
	expired.insert(makeRecord(id1, time.Now().Add(-2*time.Hour)))
	if expired.lookup(principal, id1) != nil {
		t.Fatal("expired run must be swept on lookup")
	}
	// Clamp konstruktor melawan konfigurasi tak masuk akal.
	if got := newRuntimeRunStore(0, 0).capacity; got != minRetainedRuns {
		t.Fatalf("capacity clamp low = %d", got)
	}
	if got := newRuntimeRunStore(1<<30, 0).capacity; got != maxRetainedRuns {
		t.Fatalf("capacity clamp high = %d", got)
	}
}

func TestListRuntimeEventsCallerScopedAndProjection(t *testing.T) {
	backend := newFakeInferenceBackend()
	backend.text = canaryOutput
	server := t472Server(t, backend)

	// op-2 menjalankan inferensi (event beralias); op-1 hanya status.
	runInferenceViaMCP(t, server, otherOperatorCtx())
	if text, isError := modernToolCall(t, server, operatorCtx(), "runtime_status", `{}`); isError {
		t.Fatalf("runtime_status: %s", text)
	}

	text, isError := modernToolCall(t, server, operatorCtx(), "list_runtime_events", `{}`)
	if isError {
		t.Fatalf("list_runtime_events failed: %s", text)
	}
	assertNoCanary(t, "events", text)
	if strings.Contains(text, "op-2") {
		t.Fatalf("events leak another principal identity: %s", text)
	}
	result := decodeEvents(t, text)
	if result.Total != 1 || result.Count != 1 {
		t.Fatalf("op-1 events total/count = %d/%d, want 1/1 (%s)", result.Total, result.Count, text)
	}
	for _, event := range result.Events {
		if event.Fields["alias"] == "qwen-05b" {
			t.Fatalf("op-1 must not see op-2 inference event: %+v", event)
		}
		if _, leaked := event.Fields["principal"]; leaked {
			t.Fatalf("event projects principal field: %+v", event)
		}
	}

	// op-2 melihat event inferensinya sendiri termasuk alias, tanpa konten.
	text, isError = modernToolCall(t, server, otherOperatorCtx(), "list_runtime_events", `{}`)
	if isError {
		t.Fatalf("op-2 list_runtime_events failed: %s", text)
	}
	assertNoCanary(t, "op-2 events", text)
	found := false
	for _, event := range decodeEvents(t, text).Events {
		if event.Fields["tool"] == "run_bounded_inference" && event.Fields["alias"] == "qwen-05b" {
			found = true
		}
	}
	if !found {
		t.Fatalf("op-2 must see own inference audit event: %s", text)
	}
}

func TestListRuntimeEventsPaginationNewestFirst(t *testing.T) {
	server := t472Server(t, nil)
	for _, tool := range []string{"runtime_status", "list_approved_models", "get_runtime_health", "get_runtime_metrics", "runtime_status"} {
		if text, isError := modernToolCall(t, server, operatorCtx(), tool, `{}`); isError {
			t.Fatalf("%s: %s", tool, text)
		}
	}

	text, isError := modernToolCall(t, server, operatorCtx(), "list_runtime_events", `{"limit":2,"offset":0}`)
	if isError {
		t.Fatalf("list page 1 failed: %s", text)
	}
	page1 := decodeEvents(t, text)
	if page1.Total != 5 || page1.Count != 2 {
		t.Fatalf("page1 total/count = %d/%d, want 5/2", page1.Total, page1.Count)
	}
	if page1.Events[0].Fields["tool"] != "runtime_status" || page1.Events[1].Fields["tool"] != "get_runtime_metrics" {
		t.Fatalf("page1 must be newest first [runtime_status get_runtime_metrics], got %+v", page1.Events)
	}

	// Panggilan list itu sendiri teraudit sesudah responsnya, jadi total
	// pada panggilan berikutnya bertambah satu per panggilan list.
	text, isError = modernToolCall(t, server, operatorCtx(), "list_runtime_events", `{"limit":2,"offset":4}`)
	if isError {
		t.Fatalf("list page 3 failed: %s", text)
	}
	page3 := decodeEvents(t, text)
	if page3.Total != 6 || page3.Count != 2 || page3.Events[1].Fields["tool"] != "runtime_status" {
		t.Fatalf("page3 = %+v, want total 6 with oldest runtime_status last", page3)
	}

	// Offset di luar total: halaman kosong eksplisit, bukan error.
	text, isError = modernToolCall(t, server, operatorCtx(), "list_runtime_events", `{"limit":5,"offset":250}`)
	if isError {
		t.Fatalf("list beyond total failed: %s", text)
	}
	if beyond := decodeEvents(t, text); beyond.Count != 0 || beyond.Total != 7 {
		t.Fatalf("beyond total = %+v, want count 0 total 7 (5 seed + 2 list calls)", beyond)
	}
}

func TestListRuntimeEventsBoundsAndDenied(t *testing.T) {
	server := t472Server(t, nil)
	for _, args := range []string{`{"limit":51}`, `{"limit":-1}`, `{"offset":257}`, `{"offset":-1}`, `{"filter":"tool:run"}`} {
		text, isError := modernToolCall(t, server, operatorCtx(), "list_runtime_events", args)
		if !isError || !strings.HasPrefix(text, "invalid arguments:") {
			t.Fatalf("list args %s = (%q, %v), want invalid arguments", args, text, isError)
		}
	}
	for name, ctx := range map[string]context.Context{"viewer": viewerCtx(), "unauthenticated": context.Background()} {
		text, isError := modernToolCall(t, server, ctx, "list_runtime_events", `{}`)
		if !isError || text != runtimeToolDeniedMessage {
			t.Fatalf("%s list = (%q, %v), want generic denied", name, text, isError)
		}
	}
}

func TestBoundedAuditRingCopiesAndEvicts(t *testing.T) {
	ring := newBoundedAuditRing(2)
	record := observability.LogRecord{
		Time: time.Now(), Level: observability.LevelInfo, Message: "runtime_tool.audit",
		Fields: map[string]any{"tool": "runtime_status", "principal": "op-1"},
	}
	if err := ring.Emit(record); err != nil {
		t.Fatalf("ring Emit: %v", err)
	}
	record.Fields["tool"] = "mutated-after-emit"
	snapshot := ring.snapshot()
	if len(snapshot) != 1 || snapshot[0].Fields["tool"] != "runtime_status" {
		t.Fatalf("ring must deep-copy fields on emit: %+v", snapshot)
	}
	for _, tool := range []string{"list_approved_models", "get_runtime_health"} {
		_ = ring.Emit(observability.LogRecord{
			Time: time.Now(), Level: observability.LevelInfo, Message: "runtime_tool.audit",
			Fields: map[string]any{"tool": tool, "principal": "op-1"},
		})
	}
	snapshot = ring.snapshot()
	if len(snapshot) != 2 || snapshot[0].Fields["tool"] != "list_approved_models" {
		t.Fatalf("ring must drop oldest at capacity: %+v", snapshot)
	}
}

func TestT472ToolsAdvertisedAndPolicy(t *testing.T) {
	server := t472Server(t, nil)
	names := modernToolsListNames(t, server, operatorCtx())
	for _, want := range []string{"get_inference_run_summary", "list_runtime_events"} {
		if !containsName(names, want) {
			t.Fatalf("modern tools/list missing %q: %v", want, names)
		}
	}
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			server.auditedRuntimeCall(operatorCtx(), "runtime_status", json.RawMessage(`{}`),
				func() map[string]any { return toolTextResult("{}", false) })
		}()
	}
	wg.Wait()
	if server.runStore == nil || server.AuditRing() == nil {
		t.Fatal("run store and audit ring must be bound by runtime constructors")
	}
	if got := server.AuditRing().len(); got != 8 {
		t.Fatalf("audit ring len = %d, want 8 concurrent audited calls", got)
	}
}

func TestGetSLOSummaryKnownAfterT473(t *testing.T) {
	server := sloServer(t, nil, nil)
	if !containsName(modernToolsListNames(t, server, operatorCtx()), "get_slo_summary") {
		t.Fatal("get_slo_summary must be advertised since T47.3")
	}
	// Policy test ini tidak mendeklarasikan SLO: unavailable eksplisit.
	text, isError := modernToolCall(t, server, operatorCtx(), "get_slo_summary", `{}`)
	if isError {
		t.Fatalf("get_slo_summary failed: %s", text)
	}
	var result sloSummaryResult
	if err := json.Unmarshal([]byte(text), &result); err != nil {
		t.Fatalf("unmarshal slo result: %v (%s)", err, text)
	}
	if result.Available || len(result.SLOs) != 0 {
		t.Fatalf("undeclared SLO summary = %+v, want available=false empty", result)
	}
}
