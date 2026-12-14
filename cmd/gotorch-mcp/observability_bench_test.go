// Package main — benchmark overhead kueri observabilitas TASK_47 T47.4.
// Pengukuran lokal pada host benchmark (Windows AMD64, sesuai go version
// yang dicatat pada bukti TASK_47): handler dipanggil langsung dengan
// server yang sudah terisi data secukupnya, di luar loop pengukuran.
package main

import (
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/observability"
)

func benchCatalog(b *testing.B) *Catalog {
	b.Helper()
	root := b.TempDir()
	dir := filepath.Join(root, "docs", "public", "usage", "en")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		b.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "storage.md"), []byte("# x\n\nHello\n"), 0o600); err != nil {
		b.Fatal(err)
	}
	catalog, err := NewCatalog(root)
	if err != nil {
		b.Fatal(err)
	}
	return catalog
}

func benchObservabilityServer(b *testing.B, defs []observability.SLODefinition) *Server {
	b.Helper()
	policy, err := NewRuntimePolicy(RuntimeToolsConfig{
		Enabled:      true,
		ModelAliases: []ModelAlias{{Alias: "qwen-05b", ModelName: "qwen-a", Revision: "abc123"}},
		ToolPolicies: []ToolPolicy{
			{Name: "runtime_status", Enabled: true, AuthorizedRoles: []string{"operator"}},
			{Name: "get_runtime_health", Enabled: true, AuthorizedRoles: []string{"operator"}},
			{Name: "get_runtime_metrics", Enabled: true, AuthorizedRoles: []string{"operator"}},
			{Name: "get_inference_run_summary", Enabled: true, AuthorizedRoles: []string{"operator"}},
			{Name: "list_runtime_events", Enabled: true, AuthorizedRoles: []string{"operator"}},
			{Name: "get_slo_summary", Enabled: true, AuthorizedRoles: []string{"operator"}},
		},
		Timeouts:       TimeoutConfig{MCPRequestTimeout: 30 * time.Second, InferenceTimeout: 30 * time.Second},
		SLODefinitions: defs,
	})
	if err != nil {
		b.Fatal(err)
	}
	server := NewServerWithRuntimePolicy(benchCatalog(b), policy, &RegistryRuntimeSource{Policy: policy})
	logger, err := observability.NewLogger(multiLogSink{sinks: []observability.LogSink{
		&observability.JSONSink{Writer: io.Discard},
		server.AuditRing(),
	}}, observability.LevelInfo)
	if err != nil {
		b.Fatal(err)
	}
	server.SetRuntimeAuditLogger(logger)
	for i := 0; i < 3; i++ {
		recordAuditedOutcome(server, false)
	}
	recordAuditedOutcome(server, true)
	tokens := 7
	server.recordInferenceRun("op-1",
		ModelAlias{Alias: "qwen-05b", ModelName: "qwen-a", Revision: "abc123"},
		"fake-backend", time.Now(), time.Millisecond, &tokens, 16, nil)
	// Panaskan cache FD health sekali sebelum pengukuran.
	_ = server.callGetRuntimeHealth(operatorCtx(), json.RawMessage(`{}`))
	return server
}

var benchEmptyArgs = json.RawMessage(`{}`)

func BenchmarkObservabilityHealth(b *testing.B) {
	server := benchObservabilityServer(b, nil)
	ctx := operatorCtx()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = server.callGetRuntimeHealth(ctx, benchEmptyArgs)
	}
}

func BenchmarkObservabilityMetrics(b *testing.B) {
	server := benchObservabilityServer(b, nil)
	ctx := operatorCtx()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = server.callGetRuntimeMetrics(ctx, benchEmptyArgs)
	}
}

func BenchmarkObservabilityEvents(b *testing.B) {
	server := benchObservabilityServer(b, nil)
	ctx := operatorCtx()
	raw := json.RawMessage(`{"limit":50}`)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = server.callListRuntimeEvents(ctx, raw)
	}
}

func BenchmarkObservabilityRunSummary(b *testing.B) {
	server := benchObservabilityServer(b, nil)
	ctx := operatorCtx()
	server.runStore.mu.Lock()
	var runID string
	for id := range server.runStore.byID {
		runID = id
	}
	server.runStore.mu.Unlock()
	raw := json.RawMessage(`{"run_id":"` + runID + `"}`)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = server.callGetInferenceRunSummary(ctx, raw)
	}
}

func BenchmarkObservabilitySLOHealthOnly(b *testing.B) {
	server := benchObservabilityServer(b, healthSLODefs())
	ctx := operatorCtx()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = server.callGetSLOSummary(ctx, benchEmptyArgs)
	}
}

func BenchmarkObservabilitySLOMemory(b *testing.B) {
	defs := []observability.SLODefinition{
		{Name: "resident_budget", Kind: observability.SLOKindMemoryBudget,
			Description: "Process resident set against a deployment budget.",
			Component:   observability.MemoryComponentResidentSet, Objective: 0.9, BudgetBytes: 2 << 30},
	}
	server := benchObservabilityServer(b, defs)
	ctx := operatorCtx()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = server.callGetSLOSummary(ctx, benchEmptyArgs)
	}
}

// BenchmarkAuditedCallOverhead membandingkan panggilan runtime_status
// lewat wrapper teraudit (metrik + audit + ring) dengan handler langsung
// untuk mengukur biaya tambahan pencatatan T47.x per panggilan normal.
func BenchmarkAuditedCallOverhead(b *testing.B) {
	server := benchObservabilityServer(b, nil)
	ctx := operatorCtx()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		server.auditedRuntimeCall(ctx, "runtime_status", benchEmptyArgs,
			func() map[string]any { return toolTextResult("{}", false) })
	}
}

func BenchmarkDirectRuntimeStatusBaseline(b *testing.B) {
	server := benchObservabilityServer(b, nil)
	ctx := operatorCtx()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = server.callRuntimeStatus(ctx, benchEmptyArgs)
	}
}
