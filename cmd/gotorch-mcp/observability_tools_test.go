// Package main — uji observability_tools.go (TASK_47 T47.1): health TASK_21
// terproyeksi dan ringkasan metrik registry proses dengan allowlist tetap.
// Ketersediaan eksplisit (available=false) dibedakan dari nilai nol terukur.
package main

import (
	"context"
	"encoding/json"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/observability"
)

func observabilityTestMutate(config *RuntimeToolsConfig) {
	config.ToolPolicies = append(config.ToolPolicies,
		ToolPolicy{Name: "get_runtime_health", Enabled: true, AuthorizedRoles: []string{"operator"}},
		ToolPolicy{Name: "get_runtime_metrics", Enabled: true, AuthorizedRoles: []string{"operator"}},
	)
}

func observabilityTestServer(t *testing.T, models *BoundedInferenceModels) *Server {
	t.Helper()
	return inferenceTestServer(t, models, observabilityTestMutate)
}

func viewerCtx() context.Context {
	return withRuntimeCaller(context.Background(), RuntimeCaller{Principal: "viewer-1", Roles: []string{"viewer"}, Authenticated: true})
}

func decodeHealth(t *testing.T, text string) runtimeHealthProjection {
	t.Helper()
	var projection runtimeHealthProjection
	if err := json.Unmarshal([]byte(text), &projection); err != nil {
		t.Fatalf("unmarshal health projection: %v (%s)", err, text)
	}
	return projection
}

func decodeMetrics(t *testing.T, text string) runtimeMetricsResult {
	t.Helper()
	var result runtimeMetricsResult
	if err := json.Unmarshal([]byte(text), &result); err != nil {
		t.Fatalf("unmarshal metrics result: %v (%s)", err, text)
	}
	return result
}

func metricByName(t *testing.T, result runtimeMetricsResult, name string) runtimeMetricProjection {
	t.Helper()
	for _, metric := range result.Metrics {
		if metric.Name == name {
			return metric
		}
	}
	t.Fatalf("metric %q missing from %+v", name, result.Metrics)
	return runtimeMetricProjection{}
}

func seriesByOutcome(t *testing.T, metric runtimeMetricProjection, outcome string) runtimeMetricSeriesProjection {
	t.Helper()
	for _, series := range metric.Series {
		if series.Labels["outcome"] == outcome {
			return series
		}
	}
	t.Fatalf("metric %q has no outcome=%q series: %+v", metric.Name, outcome, metric.Series)
	return runtimeMetricSeriesProjection{}
}

func TestGetRuntimeHealthReadyWithLoadedModel(t *testing.T) {
	backend := newFakeInferenceBackend()
	server := observabilityTestServer(t, inferenceTestModels(t, backend, defaultFakeLimits()))

	text, isError := modernToolCall(t, server, operatorCtx(), "get_runtime_health", `{}`)
	if isError {
		t.Fatalf("get_runtime_health failed: %s", text)
	}
	health := decodeHealth(t, text)
	if health.State != observability.HealthStateHealthy || health.Readiness != observability.ReadinessReady {
		t.Fatalf("health = state %q readiness %q, want healthy/ready (%s)", health.State, health.Readiness, text)
	}
	if health.Liveness != observability.LivenessAlive || health.Reason != observability.HealthReasonOK {
		t.Fatalf("health liveness/reason = %q/%q", health.Liveness, health.Reason)
	}
	if health.CollectedAt.IsZero() || health.Goroutines <= 0 {
		t.Fatalf("health collected_at/goroutines = %v/%d", health.CollectedAt, health.Goroutines)
	}
	if len(health.Queues) != 1 || health.Queues[0].Name != "inference" || health.Queues[0].Depth != 0 || health.Queues[0].Capacity != 0 {
		t.Fatalf("health queues = %+v, want one measured inference queue depth 0 capacity 0", health.Queues)
	}
	// Dimensi yang tidak dimiliki proses MCP tidak diproyeksikan.
	for _, forbidden := range []string{`"workers"`, `"sessions"`, `"cache_bytes"`} {
		if strings.Contains(text, forbidden) {
			t.Fatalf("health projection leaks %s: %s", forbidden, text)
		}
	}
}

func TestGetRuntimeHealthNotReadyWithoutModels(t *testing.T) {
	policy := inferenceTestPolicy(t, observabilityTestMutate)
	source := &RegistryRuntimeSource{Policy: policy, Registry: runtimeTestRegistry(t)}
	server := NewServerWithRuntimePolicy(testCatalog(t), policy, source)

	text, isError := modernToolCall(t, server, operatorCtx(), "get_runtime_health", `{}`)
	if isError {
		t.Fatalf("get_runtime_health failed: %s", text)
	}
	health := decodeHealth(t, text)
	if health.State != observability.HealthStateNotReady || health.Reason != observability.HealthReasonNoModels {
		t.Fatalf("health = state %q reason %q, want not_ready/no_models (%s)", health.State, health.Reason, text)
	}
	if !strings.Contains(text, `"queues": []`) {
		t.Fatalf("health queues must be an explicit empty array, got: %s", text)
	}
}

func TestObservabilityToolsDeniedWithoutOracle(t *testing.T) {
	server := observabilityTestServer(t, inferenceTestModels(t, newFakeInferenceBackend(), defaultFakeLimits()))
	for _, tool := range []string{"get_runtime_health", "get_runtime_metrics"} {
		for name, ctx := range map[string]context.Context{
			"viewer":          viewerCtx(),
			"unauthenticated": context.Background(),
		} {
			text, isError := modernToolCall(t, server, ctx, tool, `{}`)
			if !isError || text != runtimeToolDeniedMessage {
				t.Fatalf("%s as %s = (%q, %v), want generic denied", tool, name, text, isError)
			}
		}
		text, isError := modernToolCall(t, server, operatorCtx(), tool, `{"metric":"gotorch_tool_calls_total"}`)
		if !isError || !strings.HasPrefix(text, "invalid arguments:") {
			t.Fatalf("%s with unknown args = (%q, %v), want invalid arguments", tool, text, isError)
		}
	}
}

func TestObservabilityToolsAdvertisedModernPathOnly(t *testing.T) {
	server := observabilityTestServer(t, nil)
	names := modernToolsListNames(t, server, operatorCtx())
	for _, want := range []string{"get_runtime_health", "get_runtime_metrics"} {
		if !containsName(names, want) {
			t.Fatalf("modern tools/list missing %q: %v", want, names)
		}
	}
	if server.metricsRegistry == nil {
		t.Fatal("server from runtime constructor must bind a metrics registry")
	}
	for _, def := range docToolDefinitions() {
		name, _ := def["name"].(string)
		if name == "get_runtime_health" || name == "get_runtime_metrics" {
			t.Fatalf("legacy document tool definitions must not advertise %q", name)
		}
	}
	disabled := NewServer(testCatalog(t))
	for _, def := range disabled.toolDefinitions() {
		name, _ := def["name"].(string)
		if name == "get_runtime_health" || name == "get_runtime_metrics" {
			t.Fatalf("disabled server must not advertise %q", name)
		}
	}
}

func TestGetRuntimeMetricsUnavailableBeforeAnyRecording(t *testing.T) {
	server := observabilityTestServer(t, nil)
	text, isError := modernToolCall(t, server, operatorCtx(), "get_runtime_metrics", `{}`)
	if isError {
		t.Fatalf("get_runtime_metrics failed: %s", text)
	}
	result := decodeMetrics(t, text)
	if result.Basis != runtimeMetricsBasisCumulative || result.CollectedAt.IsZero() {
		t.Fatalf("metrics envelope basis/collected_at = %q/%v", result.Basis, result.CollectedAt)
	}
	if len(result.Metrics) != len(runtimeMetricAllowlist) {
		t.Fatalf("metrics count = %d, want allowlist %d", len(result.Metrics), len(runtimeMetricAllowlist))
	}
	for i := 1; i < len(result.Metrics); i++ {
		if result.Metrics[i-1].Name >= result.Metrics[i].Name {
			t.Fatalf("metrics not in deterministic name order: %+v", result.Metrics)
		}
	}
	for _, metric := range result.Metrics {
		if metric.Available || len(metric.Series) != 0 {
			t.Fatalf("metric %q must be unavailable before recording, got %+v", metric.Name, metric)
		}
		if metric.Kind == "" || metric.Unit == "" || metric.Aggregation == "" || metric.Description == "" {
			t.Fatalf("metric %q missing typed metadata: %+v", metric.Name, metric)
		}
	}
	if got := metricByName(t, result, metricToolDurationSeconds); got.Kind != observability.MetricKindHistogram || got.Aggregation != "cumulative_distribution" {
		t.Fatalf("duration metric kind/aggregation = %q/%q", got.Kind, got.Aggregation)
	}
}

func TestGetRuntimeMetricsRecordsToolCallsAndDuration(t *testing.T) {
	server := observabilityTestServer(t, nil)

	// Satu panggilan metrics (tercatat sesudah snapshot-nya sendiri) dan
	// satu panggilan runtime_status sukses.
	if text, isError := modernToolCall(t, server, operatorCtx(), "get_runtime_metrics", `{}`); isError {
		t.Fatalf("first get_runtime_metrics failed: %s", text)
	}
	if text, isError := modernToolCall(t, server, operatorCtx(), "runtime_status", `{}`); isError {
		t.Fatalf("runtime_status failed: %s", text)
	}
	// Penolakan viewer tercatat sebagai outcome denied.
	if _, isError := modernToolCall(t, server, viewerCtx(), "get_runtime_metrics", `{}`); !isError {
		t.Fatal("viewer get_runtime_metrics must be denied")
	}

	text, isError := modernToolCall(t, server, operatorCtx(), "get_runtime_metrics", `{}`)
	if isError {
		t.Fatalf("get_runtime_metrics failed: %s", text)
	}
	result := decodeMetrics(t, text)

	calls := metricByName(t, result, metricToolCallsTotal)
	if !calls.Available || calls.Kind != observability.MetricKindCounter || calls.Aggregation != "cumulative_total" {
		t.Fatalf("tool calls metric = %+v", calls)
	}
	success := seriesByOutcome(t, calls, "success")
	if success.Value == nil || *success.Value < 2 {
		t.Fatalf("tool calls success value = %v, want >= 2 (metrics + runtime_status)", success.Value)
	}
	denied := seriesByOutcome(t, calls, "denied")
	if denied.Value == nil || *denied.Value != 1 {
		t.Fatalf("tool calls denied value = %v, want 1", denied.Value)
	}

	duration := metricByName(t, result, metricToolDurationSeconds)
	if !duration.Available {
		t.Fatalf("tool duration metric must be available: %+v", duration)
	}
	durSeries := seriesByOutcome(t, duration, "success")
	if durSeries.Count == nil || durSeries.Sum == nil || *durSeries.Count < 2 {
		t.Fatalf("duration success count/sum = %v/%v", durSeries.Count, durSeries.Sum)
	}
	var bucketTotal uint64
	for _, count := range durSeries.BucketCounts {
		bucketTotal += count
	}
	if bucketTotal != *durSeries.Count {
		t.Fatalf("duration bucket total %d != count %d", bucketTotal, *durSeries.Count)
	}
	if len(durSeries.BucketCounts) != len(durSeries.BucketBounds)+1 {
		t.Fatalf("duration buckets %d bounds %d, want counts = bounds+1", len(durSeries.BucketCounts), len(durSeries.BucketBounds))
	}

	// Token generasi belum pernah tercatat: unavailable, bukan nol.
	generation := metricByName(t, result, metricGenerationTokensTotal)
	if generation.Available {
		t.Fatalf("generation metric must remain unavailable: %+v", generation)
	}
}

func TestGetRuntimeMetricsDistinguishesZeroFromUnavailable(t *testing.T) {
	server := observabilityTestServer(t, nil)
	if server.metricsRegistry == nil {
		t.Fatal("metrics registry must be bound")
	}
	if err := server.metricsRegistry.Add(metricToolCallsTotal, map[string]string{"outcome": "success"}, 0); err != nil {
		t.Fatalf("record zero counter: %v", err)
	}
	text, isError := modernToolCall(t, server, operatorCtx(), "get_runtime_metrics", `{}`)
	if isError {
		t.Fatalf("get_runtime_metrics failed: %s", text)
	}
	result := decodeMetrics(t, text)
	calls := metricByName(t, result, metricToolCallsTotal)
	if !calls.Available {
		t.Fatal("recorded zero counter must be available")
	}
	success := seriesByOutcome(t, calls, "success")
	if success.Value == nil || *success.Value != 0 {
		t.Fatalf("zero counter value = %v, want explicit 0", success.Value)
	}
	if metricByName(t, result, metricGenerationTokensTotal).Available {
		t.Fatal("unrecorded generation metric must stay unavailable")
	}
}

func TestGetRuntimeMetricsRecordsGenerationTokens(t *testing.T) {
	server := observabilityTestServer(t, inferenceTestModels(t, newFakeInferenceBackend(), defaultFakeLimits()))
	result := boundedInferenceResult{
		Alias: "qwen-05b", ModelName: "qwen-a", Revision: "abc123", Backend: "fake-backend",
		OutputTrust: outputTrustUntrusted, TokensGenerated: 7, FinishReason: "completed",
	}
	server.auditedRuntimeCall(operatorCtx(), "run_bounded_inference",
		json.RawMessage(`{"alias":"qwen-05b"}`),
		func() map[string]any { return toolTextResult(mustJSON(result), false) })

	text, isError := modernToolCall(t, server, operatorCtx(), "get_runtime_metrics", `{}`)
	if isError {
		t.Fatalf("get_runtime_metrics failed: %s", text)
	}
	generation := metricByName(t, decodeMetrics(t, text), metricGenerationTokensTotal)
	if !generation.Available || len(generation.Series) != 1 {
		t.Fatalf("generation metric = %+v, want one decode series", generation)
	}
	series := generation.Series[0]
	if series.Labels["kind"] != "decode" || series.Value == nil || *series.Value != 7 {
		t.Fatalf("generation series = %+v, want kind=decode value 7", series)
	}
	// Hasil inferensi harus selalu bebas dari nilai yang tidak terukur.
	for _, item := range generation.Series {
		if item.Labels["kind"] == "prefill" {
			t.Fatalf("prefill tokens must never be recorded: %+v", item)
		}
	}
}

func TestRuntimeMetricsConcurrentRecording(t *testing.T) {
	server := observabilityTestServer(t, nil)
	const calls = 16
	var wg sync.WaitGroup
	for i := 0; i < calls; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			server.auditedRuntimeCall(operatorCtx(), "runtime_status", json.RawMessage(`{}`),
				func() map[string]any { return toolTextResult("{}", false) })
			_, _ = server.collectRuntimeHealth()
		}()
	}
	wg.Wait()

	text, isError := modernToolCall(t, server, operatorCtx(), "get_runtime_metrics", `{}`)
	if isError {
		t.Fatalf("get_runtime_metrics failed: %s", text)
	}
	callsMetric := metricByName(t, decodeMetrics(t, text), metricToolCallsTotal)
	success := seriesByOutcome(t, callsMetric, "success")
	if success.Value == nil || *success.Value != calls {
		t.Fatalf("concurrent success count = %v, want %d", success.Value, calls)
	}
}

func TestObservabilityToolPolicyValidation(t *testing.T) {
	base := RuntimeToolsConfig{
		Enabled:      true,
		ModelAliases: []ModelAlias{{Alias: "qwen-05b", ModelName: "qwen-a", Revision: "abc123"}},
		Timeouts:     TimeoutConfig{MCPRequestTimeout: 30 * time.Second, InferenceTimeout: 30 * time.Second},
	}
	noRoles := base
	noRoles.ToolPolicies = []ToolPolicy{{Name: "get_runtime_health", Enabled: true}}
	if _, err := NewRuntimePolicy(noRoles); err == nil {
		t.Fatal("enabled get_runtime_health without authorized roles must be rejected (default deny)")
	}
	withRoles := base
	withRoles.ToolPolicies = []ToolPolicy{
		{Name: "get_runtime_health", Enabled: true, AuthorizedRoles: []string{"operator"}},
		{Name: "get_runtime_metrics", Enabled: true, AuthorizedRoles: []string{"operator"}},
	}
	policy, err := NewRuntimePolicy(withRoles)
	if err != nil {
		t.Fatalf("observability tool policies must validate: %v", err)
	}
	if !policy.ToolAllowed("get_runtime_health", []string{"operator"}) || policy.ToolAllowed("get_runtime_metrics", []string{"viewer"}) {
		t.Fatal("per-tool authorization for observability tools is wrong")
	}
	// get_slo_summary dikenal sejak T47.3 dengan aturan default-deny sama.
	future := base
	future.ToolPolicies = []ToolPolicy{{Name: "get_slo_summary", Enabled: true}}
	if _, err := NewRuntimePolicy(future); err == nil {
		t.Fatal("enabled get_slo_summary without authorized roles must be rejected (default deny)")
	}
	future.ToolPolicies[0].AuthorizedRoles = []string{"operator"}
	if _, err := NewRuntimePolicy(future); err != nil {
		t.Fatalf("get_slo_summary with authorized roles must validate: %v", err)
	}
}
