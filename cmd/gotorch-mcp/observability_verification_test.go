// Package main — verifikasi TASK_47 T47.4: matriks authn/authz kelima alat
// observabilitas, scoping pemanggil, batas dan paginasi, konkurensi dan
// cancellation, redaksi canary lintas permukaan, penolakan bypass allowlist,
// serta kegagalan telemetri yang gagal-aman. Pengukuran overhead ada di
// observability_bench_test.go; angka terukur dicatat pada bukti TASK_47.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/observability"
)

var observabilityToolNames = []string{
	"get_runtime_health",
	"get_runtime_metrics",
	"get_inference_run_summary",
	"list_runtime_events",
	"get_slo_summary",
}

func verificationMutate(config *RuntimeToolsConfig) {
	t472Mutate(config)
	config.ToolPolicies = append(config.ToolPolicies,
		ToolPolicy{Name: "get_slo_summary", Enabled: true, AuthorizedRoles: []string{"operator"}})
}

func verificationServer(t *testing.T, backend *fakeInferenceBackend, sloDefs []observability.SLODefinition) *Server {
	t.Helper()
	if backend == nil {
		backend = newFakeInferenceBackend()
	}
	server := inferenceTestServer(t, inferenceTestModels(t, backend, defaultFakeLimits()), func(config *RuntimeToolsConfig) {
		verificationMutate(config)
		config.SLODefinitions = sloDefs
	})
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

func unauthenticatedOperatorCtx() context.Context {
	return withRuntimeCaller(context.Background(), RuntimeCaller{Principal: "op-1", Roles: []string{"operator"}, Authenticated: false})
}

func toolCallArgs(tool string) string {
	if tool == "get_inference_run_summary" {
		return `{"run_id":"11111111111111111111111111111111"}`
	}
	return `{}`
}

// TestObservabilityAuthMatrixT474 membuktikan default-deny untuk kelima
// alat pada pemanggil tak terautentikasi, tidak terotentikasi (Authenticated
// false), dan role salah; serta sukses operator untuk alat proses.
func TestObservabilityAuthMatrixT474(t *testing.T) {
	server := verificationServer(t, nil, nil)
	deniedCtxs := map[string]context.Context{
		"no caller":         context.Background(),
		"not authenticated": unauthenticatedOperatorCtx(),
		"viewer role":       viewerCtx(),
	}
	for _, tool := range observabilityToolNames {
		for name, ctx := range deniedCtxs {
			text, isError := modernToolCall(t, server, ctx, tool, toolCallArgs(tool))
			if !isError || text != runtimeToolDeniedMessage {
				t.Fatalf("%s as %s = (%q, %v), want identical generic denial", tool, name, text, isError)
			}
		}
	}
	for _, tool := range []string{"get_runtime_health", "get_runtime_metrics", "list_runtime_events", "get_slo_summary"} {
		text, isError := modernToolCall(t, server, operatorCtx(), tool, toolCallArgs(tool))
		if isError {
			t.Fatalf("operator %s failed: %s", tool, text)
		}
	}
	// Operator dengan ID tak dikenal tetap denial generik yang sama.
	text, isError := modernToolCall(t, server, operatorCtx(), "get_inference_run_summary", toolCallArgs("get_inference_run_summary"))
	if !isError || text != runtimeToolDeniedMessage {
		t.Fatalf("operator unknown run = (%q, %v), want generic denial", text, isError)
	}
}

// TestObservabilityPerToolPolicyT474 membuktikan otorisasi per-alat: policy
// yang hanya mengaktifkan health membuat alat observabilitas lain denied
// meskipun principal dan role yang sama.
func TestObservabilityPerToolPolicyT474(t *testing.T) {
	server := inferenceTestServer(t, nil, func(config *RuntimeToolsConfig) {
		verificationMutate(config)
		kept := config.ToolPolicies[:0]
		for _, policy := range config.ToolPolicies {
			if policy.Name != "get_runtime_metrics" && policy.Name != "list_runtime_events" &&
				policy.Name != "get_slo_summary" && policy.Name != "get_inference_run_summary" {
				kept = append(kept, policy)
			}
		}
		config.ToolPolicies = kept
	})
	// inferenceTestServer dengan models nil tetap mengikat registry/store/
	// ring lewat konstruktor; yang diatur di sini adalah policy per-alat.
	if text, isError := modernToolCall(t, server, operatorCtx(), "get_runtime_health", `{}`); isError {
		t.Fatalf("enabled get_runtime_health failed: %s", text)
	}
	for _, tool := range []string{"get_runtime_metrics", "list_runtime_events", "get_slo_summary", "get_inference_run_summary"} {
		text, isError := modernToolCall(t, server, operatorCtx(), tool, toolCallArgs(tool))
		if !isError || text != runtimeToolDeniedMessage {
			t.Fatalf("policy-disabled %s = (%q, %v), want generic denial", tool, text, isError)
		}
	}
}

// TestObservabilityCallerScopingAggregatesT474 membuktikan run/event adalah
// caller-scoped sedangkan metrik adalah agregat proses yang dinyatakan
// eksplisit: total tool_calls mencakup kedua principal.
func TestObservabilityCallerScopingAggregatesT474(t *testing.T) {
	backend := newFakeInferenceBackend()
	server := verificationServer(t, backend, nil)

	runInferenceViaMCP(t, server, operatorCtx())
	runInferenceViaMCP(t, server, otherOperatorCtx())

	for principal, ctx := range map[string]context.Context{"op-1": operatorCtx(), "op-2": otherOperatorCtx()} {
		text, isError := modernToolCall(t, server, ctx, "list_runtime_events", `{"limit":50}`)
		if isError {
			t.Fatalf("%s list_runtime_events: %s", principal, text)
		}
		result := decodeEvents(t, text)
		inferenceEvents := 0
		for _, event := range result.Events {
			if event.Fields["tool"] == "run_bounded_inference" {
				inferenceEvents++
			}
		}
		// Satu panggilan inferensi sendiri; panggilan list sendiri belum
		// tercatat saat snapshot diambil.
		if inferenceEvents != 1 {
			t.Fatalf("%s sees %d inference events, want exactly own 1 (%s)", principal, inferenceEvents, text)
		}
		if strings.Contains(text, "op-1") || strings.Contains(text, "op-2") {
			t.Fatalf("%s events leak principal identity: %s", principal, text)
		}
	}

	// Metrik tetap agregat proses: dua inferensi dari dua principal terhitung.
	text, isError := modernToolCall(t, server, operatorCtx(), "get_runtime_metrics", `{}`)
	if isError {
		t.Fatalf("get_runtime_metrics: %s", text)
	}
	calls := metricByName(t, decodeMetrics(t, text), metricToolCallsTotal)
	success := seriesByOutcome(t, calls, "success")
	if success.Value == nil || *success.Value < 2 {
		t.Fatalf("aggregate tool calls success = %v, want >= 2 across principals", success.Value)
	}
}

// TestObservabilityBoundsT474 menguji batas yang diterima tepat di batas
// dan penolakan di luar batas untuk paginasi, format run ID, dan ukuran
// argumen melalui lapisan dispatch existing.
func TestObservabilityBoundsT474(t *testing.T) {
	server := verificationServer(t, nil, nil)
	for _, tool := range []string{"get_runtime_health", "get_runtime_metrics", "get_slo_summary"} {
		text, isError := modernToolCall(t, server, operatorCtx(), tool, `{"unexpected":true}`)
		if !isError || !strings.HasPrefix(text, "invalid arguments:") {
			t.Fatalf("%s unknown args = (%q, %v), want invalid arguments", tool, text, isError)
		}
	}
	// Batas paginasi event yang diterima.
	for _, args := range []string{`{"limit":1}`, `{"limit":50}`, `{"offset":256}`, `{"limit":50,"offset":256}`} {
		if text, isError := modernToolCall(t, server, operatorCtx(), "list_runtime_events", args); isError {
			t.Fatalf("list args %s must succeed: %s", args, text)
		}
	}
	for _, args := range []string{`{"limit":0,"offset":-1}`, `{"limit":51}`, `{"offset":257}`} {
		// limit 0 saja berarti default; gabungan dengan offset negatif
		// tetap invalid karena offset di luar rentang.
		text, isError := modernToolCall(t, server, operatorCtx(), "list_runtime_events", args)
		if !isError || !strings.HasPrefix(text, "invalid arguments:") {
			t.Fatalf("list args %s = (%q, %v), want invalid arguments", args, text, isError)
		}
	}
	for _, runID := range []string{
		"1111111111111111111111111111111",   // 31
		"111111111111111111111111111111111", // 33
		"1111111111111111111111111111111g",  // non-hex
		"../../etc/passwd",
		"https://example.com/run",
		"",
	} {
		args := fmt.Sprintf(`{"run_id":%q}`, runID)
		text, isError := modernToolCall(t, server, operatorCtx(), "get_inference_run_summary", args)
		if !isError || text != runtimeToolDeniedMessage {
			t.Fatalf("run_id %q = (%q, %v), want generic denial", runID, text, isError)
		}
	}
	// Argumen melebihi batas dispatch 64 KiB ditolak sebelum handler.
	huge := `{"pad":"` + strings.Repeat("x", 70<<10) + `"}`
	text, isError := modernToolCall(t, server, operatorCtx(), "get_runtime_metrics", huge)
	if !isError || !strings.Contains(text, "exceed size limit") {
		t.Fatalf("oversized args = (%q, %v), want size-limit rejection", text, isError)
	}
}

// TestObservabilityCancellationT474 membuktikan konteks yang sudah batal
// berhenti di gerbang handler kelima alat tanpa mengembalikan data.
func TestObservabilityCancellationT474(t *testing.T) {
	server := verificationServer(t, nil, healthSLODefs())
	ctx, cancel := context.WithCancel(operatorCtx())
	cancel()
	results := map[string]map[string]any{
		"get_runtime_health":        server.callGetRuntimeHealth(ctx, json.RawMessage(`{}`)),
		"get_runtime_metrics":       server.callGetRuntimeMetrics(ctx, json.RawMessage(`{}`)),
		"get_inference_run_summary": server.callGetInferenceRunSummary(ctx, json.RawMessage(`{"run_id":"11111111111111111111111111111111"}`)),
		"list_runtime_events":       server.callListRuntimeEvents(ctx, json.RawMessage(`{}`)),
		"get_slo_summary":           server.callGetSLOSummary(ctx, json.RawMessage(`{}`)),
	}
	for tool, result := range results {
		text, isError := toolResultParts(result)
		if !isError || text != runtimeRequestCancelled {
			t.Fatalf("cancelled %s = (%q, %v), want request cancelled", tool, text, isError)
		}
	}
}

// TestObservabilityConcurrentMixedT474 menjalankan campuran kueri
// observabilitas konkuren lewat handler dan wrapper teraudit; ring harus
// memuat tepat panggilan teraudit milik pemanggil sesudahnya.
func TestObservabilityConcurrentMixedT474(t *testing.T) {
	server := verificationServer(t, nil, healthSLODefs())
	const workers = 8
	const perWorker = 4
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < perWorker; i++ {
				_ = server.callGetRuntimeHealth(operatorCtx(), json.RawMessage(`{}`))
				_ = server.callGetRuntimeMetrics(operatorCtx(), json.RawMessage(`{}`))
				_ = server.callListRuntimeEvents(operatorCtx(), json.RawMessage(`{"limit":5}`))
				_ = server.callGetSLOSummary(operatorCtx(), json.RawMessage(`{}`))
				server.auditedRuntimeCall(operatorCtx(), "runtime_status", json.RawMessage(`{}`),
					func() map[string]any { return toolTextResult("{}", false) })
			}
		}()
	}
	wg.Wait()

	text, isError := modernToolCall(t, server, operatorCtx(), "list_runtime_events", `{"limit":50,"offset":0}`)
	if isError {
		t.Fatalf("list after concurrent load: %s", text)
	}
	result := decodeEvents(t, text)
	if result.Total != workers*perWorker {
		t.Fatalf("ring total for caller = %d, want %d audited calls (%s)", result.Total, workers*perWorker, text)
	}
}

// TestObservabilityRedactionCanariesT474 menanam canary prompt, completion,
// document, token, kredensial, dan path pada jalur inferensi dan jalur
// audit langsung; tidak satu pun boleh muncul pada permukaan observabilitas
// (respons sinkron inferensi sendiri adalah pengecualian kontrak TASK_46
// yang mengembalikan output kepada pemanggilnya).
func TestObservabilityRedactionCanariesT474(t *testing.T) {
	backend := newFakeInferenceBackend()
	backend.text = canaryOutput
	server := verificationServer(t, backend, healthSLODefs())

	result := runInferenceViaMCP(t, server, operatorCtx())
	summaryArgs := fmt.Sprintf(`{"run_id":%q}`, result.RunID)
	surfaces := map[string]string{}
	for tool, args := range map[string]string{
		"get_inference_run_summary": summaryArgs,
		"list_runtime_events":       `{"limit":50}`,
		"get_runtime_metrics":       `{}`,
		"get_runtime_health":        `{}`,
		"get_slo_summary":           `{}`,
	} {
		text, isError := modernToolCall(t, server, operatorCtx(), tool, args)
		if isError {
			t.Fatalf("%s surface failed: %s", tool, text)
		}
		surfaces[tool] = text
		assertNoCanary(t, tool+" surface", text)
		if strings.Contains(text, canaryPathLike) || strings.Contains(text, "canary-token") {
			t.Fatalf("%s leaks path/token canary: %s", tool, text)
		}
	}

	// Jalur audit langsung: record dengan canary pada kunci sensitif, kunci
	// path, nilai mirip token, dan isi dokumen harus teredaksi Logger
	// sebelum mencapai ring.
	logger := server.auditLogger
	if logger == nil {
		t.Fatal("verification server must bind audit logger")
	}
	logger.Log(observability.LogRecord{
		Level: observability.LevelInfo, Message: "runtime_tool.audit", Component: "gotorch-mcp-runtime",
		Stage: observability.StageToolExecution, Phase: observability.PhaseFinish,
		Fields: map[string]any{
			"tool":      "run_bounded_inference",
			"decision":  "allowed",
			"reason":    "success",
			"principal": "op-1",
			"prompt":    canaryPrompt,
			"output":    canaryOutput,
			"document":  "document-content-canary-xyz",
			"token":     canaryTokenLike,
			"path":      canaryPathLike,
			"note":      "password=hunter2-canary-xyz",
			"alias":     "qwen-05b",
		},
	})
	text, _ := modernToolCall(t, server, operatorCtx(), "list_runtime_events", `{"limit":50}`)
	assertNoCanary(t, "events after seeded audit canaries", text)
	for _, leaked := range []string{"document-content-canary", "hunter2-canary", "sk-canary", "C:\\canary", "secret\\model"} {
		if strings.Contains(text, leaked) {
			t.Fatalf("redacted audit event leaks %q: %s", leaked, text)
		}
	}
	// Record tersimpan di ring sendiri juga bersih.
	for _, record := range server.AuditRing().snapshot() {
		encoded, _ := json.Marshal(record)
		assertNoCanary(t, "stored audit record", string(encoded))
		if strings.Contains(string(encoded), "hunter2") {
			t.Fatalf("stored record leaks credential canary: %s", encoded)
		}
	}
}

// TestObservabilityAllowlistBypassT474 membuktikan argumen kueri bebas —
// nama metrik, label, ekspresi, filter log, trace ID, spoof principal —
// serta varian nama alat tidak dapat menembus allowlist.
func TestObservabilityAllowlistBypassT474(t *testing.T) {
	server := verificationServer(t, nil, healthSLODefs())
	bypassArgs := map[string][]string{
		"get_runtime_metrics": {
			`{"metric":"gotorch_gateway_requests_total"}`,
			`{"labels":{"outcome":"success"}}`,
			`{"query":"sum(gotorch_tool_calls_total)"}`,
			`{"expression":"rate(x[1h])"}`,
			`{"name":"gotorch_tool_calls_total"}`,
		},
		"list_runtime_events": {
			`{"trace_id":"11111111111111111111111111111111"}`,
			`{"principal":"op-2"}`,
			`{"filter":"tool=run_bounded_inference"}`,
			`{"query":"canary"}`,
			`{"tool":"run_bounded_inference"}`,
		},
		"get_runtime_health": {`{"scope":"diagnostics.read"}`},
		"get_slo_summary":    {`{"name":"queue_saturation"}`},
	}
	for tool, argList := range bypassArgs {
		for _, args := range argList {
			text, isError := modernToolCall(t, server, operatorCtx(), tool, args)
			if !isError || !strings.HasPrefix(text, "invalid arguments:") {
				t.Fatalf("%s bypass args %s = (%q, %v), want invalid arguments", tool, args, text, isError)
			}
		}
	}
	for _, spoofed := range []string{"Get_Runtime_Metrics", "get_runtime_metrics ", " get_runtime_metrics", "get_runtime_metric", "list_runtime_event"} {
		text, isError := modernToolCall(t, server, operatorCtx(), spoofed, `{}`)
		if !isError || !strings.HasPrefix(text, "unknown tool") {
			t.Fatalf("spoofed tool %q = (%q, %v), want unknown tool", spoofed, text, isError)
		}
	}
}

type failingLogSink struct{}

func (failingLogSink) Emit(observability.LogRecord) error { return errors.New("sink unavailable") }

// TestObservabilityFailureSafetyT474 membuktikan registry nil, label
// invalid, dan sink audit gagal tidak merusak hasil panggilan maupun
// mengubah nilai menjadi nol karangan.
func TestObservabilityFailureSafetyT474(t *testing.T) {
	// Server tanpa registry/store/ring yang terikat (konstruktor polos
	// dipertahankan dalam test ini): metrik unavailable, SLO metrik
	// insufficient, health tetap menjawab dari kontraknya.
	server := sloServer(t, nil, []observability.SLODefinition{{
		Name: "tool_error_rate", Kind: observability.SLOKindErrorRate,
		Description: "Tool call error ratio.", MetricName: "gotorch_tool_calls_total", Objective: 0.01,
	}})
	server.metricsRegistry = nil

	text, isError := modernToolCall(t, server, operatorCtx(), "get_runtime_metrics", `{}`)
	if isError {
		t.Fatalf("metrics without registry failed: %s", text)
	}
	for _, metric := range decodeMetrics(t, text).Metrics {
		if metric.Available {
			t.Fatalf("metric %q must be unavailable without registry: %+v", metric.Name, metric)
		}
	}
	text, isError = modernToolCall(t, server, operatorCtx(), "get_slo_summary", `{}`)
	if isError {
		t.Fatalf("slo without registry failed: %s", text)
	}
	slo := sloByName(t, decodeSLOSummary(t, text), "tool_error_rate")
	if slo.State != observability.SLOStateInsufficientData || slo.Value != nil {
		t.Fatalf("error-rate without registry = %+v, want insufficient_data", slo)
	}
	if text, isError := modernToolCall(t, server, operatorCtx(), "get_runtime_health", `{}`); isError {
		t.Fatalf("health without registry failed: %s", text)
	}

	// Label di luar himpunan tertutup ditolak registry dan tidak muncul
	// sebagai series karangan pada respons berikutnya.
	server2 := sloServer(t, nil, nil)
	if err := server2.metricsRegistry.Observe(metricToolDurationSeconds, map[string]string{"outcome": "bogus"}, 1); err == nil {
		t.Fatal("registry must reject bogus outcome label")
	}
	text, isError = modernToolCall(t, server2, operatorCtx(), "get_runtime_metrics", `{}`)
	if isError {
		t.Fatalf("metrics after rejected observe failed: %s", text)
	}
	if strings.Contains(text, "bogus") {
		t.Fatalf("rejected label leaked into metrics response: %s", text)
	}

	// Sink audit gagal pada tee: hasil panggilan tetap sukses, ring tetap
	// menerima salinannya, dan kegagalan terhitung pada Logger.
	server3 := verificationServer(t, nil, nil)
	failingLogger, err := observability.NewLogger(multiLogSink{sinks: []observability.LogSink{
		failingLogSink{}, server3.AuditRing(),
	}}, observability.LevelInfo)
	if err != nil {
		t.Fatalf("failing logger: %v", err)
	}
	server3.SetRuntimeAuditLogger(failingLogger)
	result := server3.auditedRuntimeCall(operatorCtx(), "runtime_status", json.RawMessage(`{}`),
		func() map[string]any { return toolTextResult("{}", false) })
	if text, isError := toolResultParts(result); isError || text != "{}" {
		t.Fatalf("audited call with failing sink = (%q, %v), want unaffected success", text, isError)
	}
	if server3.AuditRing().len() != 1 {
		t.Fatalf("ring len with failing sibling sink = %d, want 1", server3.AuditRing().len())
	}
	if stats := failingLogger.Stats(); stats.SinkErrors == 0 {
		t.Fatalf("sink failure must be counted, stats=%+v", stats)
	}
}

// TestObservabilityMissingInstrumentationT474: SLO metrik dan memori KV
// pada server baru semuanya insufficient_data — tidak ada yang dilaporkan
// sebagai nol terukur atau met.
func TestObservabilityMissingInstrumentationT474(t *testing.T) {
	defs := []observability.SLODefinition{
		{Name: "tool_error_rate", Kind: observability.SLOKindErrorRate, Description: "x",
			MetricName: "gotorch_tool_calls_total", Objective: 0.01},
		{Name: "kv_budget", Kind: observability.SLOKindMemoryBudget, Description: "x",
			Component: observability.MemoryComponentKVCache, Objective: 0.9, BudgetBytes: 1 << 30},
	}
	server := sloServer(t, nil, defs)
	text, isError := modernToolCall(t, server, operatorCtx(), "get_slo_summary", `{}`)
	if isError {
		t.Fatalf("get_slo_summary failed: %s", text)
	}
	for _, slo := range decodeSLOSummary(t, text).SLOs {
		if slo.State != observability.SLOStateInsufficientData || slo.Value != nil {
			t.Fatalf("%s = %+v, want insufficient_data without value on fresh process", slo.Name, slo)
		}
	}
}

// --- Review pasca-T47.5: regresi untuk perbaikan yang ditemukan saat
// peninjauan adversarial atas implementasi T47.1–T47.4. ---

func auditRecordForRing(tool string) observability.LogRecord {
	return observability.LogRecord{
		Level: observability.LevelInfo, Message: "runtime_tool.audit",
		Fields: map[string]any{"tool": tool, "principal": "op-1"},
	}
}

// TestBoundedAuditRingZeroValueReview: ring nilai-nol dan ring dengan
// kapasitas preset tetapi records belum teralokasi tidak boleh panic,
// menimpa kapasitas preset yang sah, atau mengindeks di luar slice.
func TestBoundedAuditRingZeroValueReview(t *testing.T) {
	zero := &boundedAuditRing{}
	if err := zero.Emit(auditRecordForRing("runtime_status")); err != nil {
		t.Fatalf("zero ring Emit: %v", err)
	}
	if err := zero.Emit(auditRecordForRing("list_approved_models")); err != nil {
		t.Fatalf("zero ring Emit 2: %v", err)
	}
	snapshot := zero.snapshot()
	if len(snapshot) != 1 || snapshot[0].Fields["tool"] != "list_approved_models" {
		t.Fatalf("zero ring snapshot = %+v, want clamped capacity 1 with latest record", snapshot)
	}

	preset := &boundedAuditRing{capacity: 3}
	for _, tool := range []string{"a", "b", "c", "d"} {
		_ = preset.Emit(auditRecordForRing(tool))
	}
	snapshot = preset.snapshot()
	if len(snapshot) != 3 || snapshot[0].Fields["tool"] != "b" || snapshot[2].Fields["tool"] != "d" {
		t.Fatalf("preset ring snapshot = %+v, want last 3 records b/c/d in order", snapshot)
	}

	mismatched := &boundedAuditRing{capacity: 99, records: make([]observability.LogRecord, 2)}
	for _, tool := range []string{"a", "b", "c"} {
		_ = mismatched.Emit(auditRecordForRing(tool))
	}
	snapshot = mismatched.snapshot()
	if len(snapshot) != 2 || snapshot[0].Fields["tool"] != "b" || snapshot[1].Fields["tool"] != "c" {
		t.Fatalf("mismatched ring snapshot = %+v, want allocated length 2 to win over capacity field", snapshot)
	}
}

// TestRuntimeRunStoreZeroValueReview: insert pada store nilai-nol tidak
// boleh panic pada map nil dan record tetap dapat di-lookup pemiliknya.
func TestRuntimeRunStoreZeroValueReview(t *testing.T) {
	store := &runtimeRunStore{}
	id := "11111111111111111111111111111111"
	inserted := store.insert(&runtimeRunRecord{
		RunID: id, Principal: "op-1", Alias: "qwen-05b", FinishReason: "completed",
	})
	if inserted != id {
		t.Fatalf("zero store insert = %q, want %q", inserted, id)
	}
	if store.lookup("op-1", id) == nil {
		t.Fatal("zero store lookup must succeed after lazy init")
	}
	if store.lookup("op-2", id) != nil {
		t.Fatal("zero store cross-principal lookup must miss")
	}
}

// TestRuntimeMetricAllowlistCompleteReview: setiap nama allowlist harus
// ada di indeks definisi dengan kind valid, unit, dan deskripsi non-kosong
// agar respons tidak pernah membawa kind kosong diam-diam.
func TestRuntimeMetricAllowlistCompleteReview(t *testing.T) {
	if len(runtimeMetricAllowlist) != 3 {
		t.Fatalf("allowlist size = %d, want 3", len(runtimeMetricAllowlist))
	}
	for _, name := range runtimeMetricAllowlist {
		def, ok := runtimeMetricDefinitions[name]
		if !ok {
			t.Fatalf("allowlist metric %q missing from definitions index", name)
		}
		if !def.Kind.Valid() || def.Unit == "" || def.Description == "" {
			t.Fatalf("allowlist metric %q definition incomplete: %+v", name, def)
		}
	}
}

// TestHealthReadyOnlyAllowlistedAliasesReview: runtime Ready yang terikat
// di bawah alias di luar allowlist policy tidak boleh membuat health
// mengaku ready, dan kedalaman antreannya tidak boleh terhitung.
func TestHealthReadyOnlyAllowlistedAliasesReview(t *testing.T) {
	backend := newFakeInferenceBackend()
	models := NewBoundedInferenceModels()
	models.Add("not-allowlisted", makeFakeRuntime(t, backend, defaultFakeLimits()))
	server := inferenceTestServer(t, models, func(config *RuntimeToolsConfig) {
		verificationMutate(config)
	})

	text, isError := modernToolCall(t, server, operatorCtx(), "get_runtime_health", `{}`)
	if isError {
		t.Fatalf("get_runtime_health failed: %s", text)
	}
	health := decodeHealth(t, text)
	if health.Readiness == observability.ReadinessReady || health.State == observability.HealthStateHealthy {
		t.Fatalf("health with only foreign-alias runtime = %+v, want not ready", health)
	}
	if len(health.Queues) != 1 || health.Queues[0].Depth != 0 {
		t.Fatalf("health queues = %+v, want measured inference queue with foreign depth excluded", health.Queues)
	}
}
