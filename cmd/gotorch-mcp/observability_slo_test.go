// Package main — uji TASK_47 T47.3: get_slo_summary hanya mengevaluasi SLO
// terdeklarasi operator, membedakan met/breached/insufficient_data secara
// jujur, dan tidak pernah menyimpulkan sehat dari data absen. ReferenceSLOs
// TASK_21 tidak diekspos otomatis.
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/observability"
)

func sloTestMutate(defs []observability.SLODefinition) func(*RuntimeToolsConfig) {
	return func(config *RuntimeToolsConfig) {
		t472Mutate(config)
		config.ToolPolicies = append(config.ToolPolicies,
			ToolPolicy{Name: "get_slo_summary", Enabled: true, AuthorizedRoles: []string{"operator"}})
		config.SLODefinitions = defs
	}
}

func sloServer(t *testing.T, models *BoundedInferenceModels, defs []observability.SLODefinition) *Server {
	t.Helper()
	return inferenceTestServer(t, models, sloTestMutate(defs))
}

func decodeSLOSummary(t *testing.T, text string) sloSummaryResult {
	t.Helper()
	var result sloSummaryResult
	if err := json.Unmarshal([]byte(text), &result); err != nil {
		t.Fatalf("unmarshal slo summary: %v (%s)", err, text)
	}
	return result
}

func sloByName(t *testing.T, result sloSummaryResult, name string) sloSummaryProjection {
	t.Helper()
	for _, slo := range result.SLOs {
		if slo.Name == name {
			return slo
		}
	}
	t.Fatalf("SLO %q missing from %+v", name, result.SLOs)
	return sloSummaryProjection{}
}

func recordAuditedOutcome(server *Server, isError bool) {
	var result map[string]any
	if isError {
		result = toolTextResult("inference failed", true)
	} else {
		result = toolTextResult("{}", false)
	}
	server.auditedRuntimeCall(operatorCtx(), "runtime_status", json.RawMessage(`{}`),
		func() map[string]any { return result })
}

func healthSLODefs() []observability.SLODefinition {
	return []observability.SLODefinition{
		{Name: "worker_availability", Kind: observability.SLOKindWorkerAvailability,
			Description: "Ready workers divided by registered workers.", Objective: 0.99, WindowSeconds: 600},
		{Name: "queue_saturation", Kind: observability.SLOKindQueueSaturation,
			Description: "Deepest queue utilization across reported queues.", Objective: 0.8, WindowSeconds: 600},
	}
}

func TestGetSLOSummaryNoneDeclared(t *testing.T) {
	server := sloServer(t, nil, nil)
	text, isError := modernToolCall(t, server, operatorCtx(), "get_slo_summary", `{}`)
	if isError {
		t.Fatalf("get_slo_summary failed: %s", text)
	}
	// ReferenceSLOs TASK_21 tidak boleh muncul tanpa deklarasi operator.
	if strings.Contains(text, "gateway_error_rate") || strings.Contains(text, "resident_memory_budget") {
		t.Fatalf("undeclared reference SLOs leaked: %s", text)
	}
	result := decodeSLOSummary(t, text)
	if result.Available || len(result.SLOs) != 0 || result.UnavailableReason != sloSummaryUnavailableReason {
		t.Fatalf("none-declared summary = %+v", result)
	}
	if result.Basis != sloSummaryBasis || result.CollectedAt.IsZero() {
		t.Fatalf("summary basis/collected_at = %q/%v", result.Basis, result.CollectedAt)
	}
}

func TestGetSLOSummaryHealthInsufficientNotHealthy(t *testing.T) {
	// Tanpa model termuat: worker total 0 dan antrean inference berkapsitas
	// 0 (tak diketahui) — keduanya insufficient_data, bukan met.
	server := sloServer(t, nil, healthSLODefs())
	text, isError := modernToolCall(t, server, operatorCtx(), "get_slo_summary", `{}`)
	if isError {
		t.Fatalf("get_slo_summary failed: %s", text)
	}
	result := decodeSLOSummary(t, text)
	if !result.Available {
		t.Fatalf("declared SLO summary must be available: %+v", result)
	}
	for _, name := range []string{"worker_availability", "queue_saturation"} {
		slo := sloByName(t, result, name)
		if slo.State != observability.SLOStateInsufficientData {
			t.Fatalf("%s state = %q, want insufficient_data (%s)", name, slo.State, text)
		}
		if slo.Value != nil {
			t.Fatalf("%s value = %v, want omitted when insufficient", name, *slo.Value)
		}
		if slo.Source != "health" || slo.Unit != "ratio" || slo.WindowSeconds != 600 {
			t.Fatalf("%s source/unit/window = %q/%q/%d", name, slo.Source, slo.Unit, slo.WindowSeconds)
		}
	}
}

func TestGetSLOSummaryErrorRateMetAndBreached(t *testing.T) {
	defs := []observability.SLODefinition{
		{Name: "tool_error_rate_strict", Kind: observability.SLOKindErrorRate,
			Description: "Tool calls ending in error divided by completed outcomes.",
			MetricName:  "gotorch_tool_calls_total", Objective: 0.01, WindowSeconds: 3600},
		{Name: "tool_error_rate_lenient", Kind: observability.SLOKindErrorRate,
			Description: "Same ratio against a deployment lenient objective.",
			MetricName:  "gotorch_tool_calls_total", Objective: 0.5, WindowSeconds: 3600},
	}
	server := sloServer(t, nil, defs)
	for i := 0; i < 3; i++ {
		recordAuditedOutcome(server, false)
	}
	recordAuditedOutcome(server, true)

	text, isError := modernToolCall(t, server, operatorCtx(), "get_slo_summary", `{}`)
	if isError {
		t.Fatalf("get_slo_summary failed: %s", text)
	}
	result := decodeSLOSummary(t, text)
	strict := sloByName(t, result, "tool_error_rate_strict")
	if strict.State != observability.SLOStateBreached || strict.Value == nil || *strict.Value != 0.25 {
		t.Fatalf("strict error rate = state %q value %v, want breached 0.25 (%s)", strict.State, strict.Value, text)
	}
	if strict.Source != "metrics" || strict.Unit != "ratio" || strict.Objective != 0.01 || strict.WindowSeconds != 3600 {
		t.Fatalf("strict metadata = %+v", strict)
	}
	lenient := sloByName(t, result, "tool_error_rate_lenient")
	if lenient.State != observability.SLOStateMet || lenient.Value == nil || *lenient.Value != 0.25 {
		t.Fatalf("lenient error rate = state %q value %v, want met 0.25", lenient.State, lenient.Value)
	}
}

func TestGetSLOSummaryLatencyInsufficientThenMeasured(t *testing.T) {
	defs := []observability.SLODefinition{
		{Name: "tool_latency_avg", Kind: observability.SLOKindLatencyAvg,
			Description: "Average tool duration.", MetricName: "gotorch_tool_duration_seconds", Objective: 60},
		{Name: "tool_latency_p95", Kind: observability.SLOKindLatencyP95Bucket,
			Description: "Bucket-resolution p95 tool duration.", MetricName: "gotorch_tool_duration_seconds", Objective: 5},
	}
	server := sloServer(t, nil, defs)

	// Belum ada pencatatan: insufficient dengan unit dari definisi metrik.
	text, isError := modernToolCall(t, server, operatorCtx(), "get_slo_summary", `{}`)
	if isError {
		t.Fatalf("get_slo_summary failed: %s", text)
	}
	fresh := decodeSLOSummary(t, text)
	for _, name := range []string{"tool_latency_avg", "tool_latency_p95"} {
		slo := sloByName(t, fresh, name)
		if slo.State != observability.SLOStateInsufficientData || slo.Value != nil || slo.Unit != "seconds" {
			t.Fatalf("fresh %s = %+v, want insufficient_data seconds without value", name, slo)
		}
	}

	recordAuditedOutcome(server, false)
	recordAuditedOutcome(server, false)
	text, isError = modernToolCall(t, server, operatorCtx(), "get_slo_summary", `{}`)
	if isError {
		t.Fatalf("get_slo_summary failed: %s", text)
	}
	measured := decodeSLOSummary(t, text)
	avg := sloByName(t, measured, "tool_latency_avg")
	if avg.State != observability.SLOStateMet || avg.Value == nil || *avg.Value < 0 {
		t.Fatalf("measured avg = %+v, want met with finite value", avg)
	}
	p95 := sloByName(t, measured, "tool_latency_p95")
	// Nilai adalah batas atas bucket pertama yang mencapai 95%; panggilan
	// palsu nyaris nol detik sehingga batasnya salah satu bucket awal
	// (di bawah race bisa bergeser dari 0.001 ke 0.005).
	if p95.State != observability.SLOStateMet || p95.Value == nil || *p95.Value <= 0 || *p95.Value > 0.01 {
		t.Fatalf("measured p95 bucket = %+v, want met at an early bucket bound <= 0.01", p95)
	}
}

func TestGetSLOSummaryMemorySourcesHonest(t *testing.T) {
	defs := []observability.SLODefinition{
		{Name: "resident_budget", Kind: observability.SLOKindMemoryBudget,
			Description: "Process resident set against a deployment budget.",
			Component:   observability.MemoryComponentResidentSet, Objective: 0.9, BudgetBytes: 2 << 30},
		{Name: "kv_budget", Kind: observability.SLOKindMemoryBudget,
			Description: "KV cache against a deployment budget (adapter MCP owns no KV accounting).",
			Component:   observability.MemoryComponentKVCache, Objective: 0.9, BudgetBytes: 1 << 30},
	}
	server := sloServer(t, nil, defs)
	text, isError := modernToolCall(t, server, operatorCtx(), "get_slo_summary", `{}`)
	if isError {
		t.Fatalf("get_slo_summary failed: %s", text)
	}
	result := decodeSLOSummary(t, text)
	kv := sloByName(t, result, "kv_budget")
	if kv.State != observability.SLOStateInsufficientData || kv.Value != nil || kv.Source != "memory" {
		t.Fatalf("kv budget = %+v, want insufficient_data (KV unavailable in MCP process)", kv)
	}
	resident := sloByName(t, result, "resident_budget")
	// RSS terukur di Windows/Linux; platform tanpa pengukuran tetap
	// insufficient_data — keduanya jujur, breached terhadap 2 GiB tidak.
	if resident.State == observability.SLOStateBreached {
		t.Fatalf("resident budget must not breach a 2 GiB budget in tests: %+v", resident)
	}
	if resident.State == observability.SLOStateMet && (resident.Value == nil || *resident.Value < 0 || *resident.Value > 0.9) {
		t.Fatalf("resident met value out of range: %+v", resident)
	}
	if resident.State == observability.SLOStateInsufficientData && resident.Value != nil {
		t.Fatalf("resident insufficient must omit value: %+v", resident)
	}
}

func TestGetSLOSummaryDeniedAndArgs(t *testing.T) {
	server := sloServer(t, nil, healthSLODefs())
	for name, ctx := range map[string]context.Context{"viewer": viewerCtx(), "unauthenticated": context.Background()} {
		text, isError := modernToolCall(t, server, ctx, "get_slo_summary", `{}`)
		if !isError || text != runtimeToolDeniedMessage {
			t.Fatalf("%s get_slo_summary = (%q, %v), want generic denied", name, text, isError)
		}
	}
	text, isError := modernToolCall(t, server, operatorCtx(), "get_slo_summary", `{"name":"queue_saturation"}`)
	if !isError || !strings.HasPrefix(text, "invalid arguments:") {
		t.Fatalf("slo summary with args = (%q, %v), want invalid arguments", text, isError)
	}
	for _, def := range docToolDefinitions() {
		if def["name"] == "get_slo_summary" {
			t.Fatal("legacy definitions must not advertise get_slo_summary")
		}
	}
}

func TestSLODeclarationValidation(t *testing.T) {
	validDef := observability.SLODefinition{
		Name: "queue_saturation", Kind: observability.SLOKindQueueSaturation,
		Description: "Deepest queue utilization.", Objective: 0.8, WindowSeconds: 600,
	}
	base := RuntimeToolsConfig{
		Enabled:      true,
		ModelAliases: []ModelAlias{{Alias: "qwen-05b", ModelName: "qwen-a", Revision: "abc123"}},
		ToolPolicies: []ToolPolicy{{Name: "get_slo_summary", Enabled: true, AuthorizedRoles: []string{"operator"}}},
	}
	cases := []struct {
		name string
		defs []observability.SLODefinition
	}{
		{"duplicate names", []observability.SLODefinition{validDef, validDef}},
		{"invalid objective", []observability.SLODefinition{{Name: "bad", Kind: observability.SLOKindQueueSaturation, Description: "x", Objective: 2}}},
		{"error rate selects outcome", []observability.SLODefinition{{Name: "bad", Kind: observability.SLOKindErrorRate, Description: "x", MetricName: "gotorch_tool_calls_total", Objective: 0.01, Labels: map[string]string{"outcome": "error"}}}},
		{"unknown kind", []observability.SLODefinition{{Name: "bad", Kind: observability.SLOKind("nope"), Description: "x", Objective: 0.5}}},
	}
	for _, tc := range cases {
		config := base
		config.SLODefinitions = tc.defs
		if _, err := NewRuntimePolicy(config); err == nil {
			t.Fatalf("%s must be rejected at startup", tc.name)
		}
	}
	config := base
	for i := 0; i < MaxSLODefinitions+1; i++ {
		config.SLODefinitions = append(config.SLODefinitions, observability.SLODefinition{
			Name: fmt.Sprintf("slo_%02d", i), Kind: observability.SLOKindQueueSaturation,
			Description: "x", Objective: 0.8,
		})
	}
	if _, err := NewRuntimePolicy(config); err == nil {
		t.Fatal("more than MaxSLODefinitions must be rejected")
	}
	// Disabled dengan SLO terkonfigurasi juga ditolak (fail-closed bentuk).
	disabled := RuntimeToolsConfig{SLODefinitions: []observability.SLODefinition{validDef}}
	if err := disabled.Validate(); err == nil {
		t.Fatal("SLO definitions while disabled must be rejected")
	}
	// ReferenceSLOs dapat dideklarasikan operator secara eksplisit karena
	// masing-masing lolos validasi yang sama.
	config = base
	config.SLODefinitions = observability.ReferenceSLOs()
	if _, err := NewRuntimePolicy(config); err != nil {
		t.Fatalf("explicitly declared reference SLOs must validate: %v", err)
	}
}
