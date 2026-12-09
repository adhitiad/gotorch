package gateway

import (
	"context"
	"strings"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/observability"
)

func TestHealthEndpointsSeparateLivenessReadiness(t *testing.T) {
	srv := newTestServer(t, &fakeChat{text: "x"}, Config{})
	h := srv.Handler()

	rec := doRequest(t, h, "GET", "/healthz", "", nil)
	body := decodeBody(t, rec)
	if rec.Code != 200 || body["status"] != "ok" || body["state"] != "ok" || body["ready"] != true {
		t.Fatalf("healthz sehat=%d %s", rec.Code, rec.Body.String())
	}
	rec = doRequest(t, h, "GET", "/readyz", "", nil)
	body = decodeBody(t, rec)
	if rec.Code != 200 || body["status"] != "ready" || body["state"] != "healthy" || body["ready"] != true {
		t.Fatalf("readyz sehat=%d %s", rec.Code, rec.Body.String())
	}
	rec = doRequest(t, h, "GET", "/diagnostics", "", nil)
	body = decodeBody(t, rec)
	health, ok := body["health"].(map[string]any)
	if !ok {
		t.Fatalf("diagnostics tanpa health: %s", rec.Body.String())
	}
	if health["state"] != "healthy" || health["liveness"] != "alive" {
		t.Fatalf("health=%v", health)
	}
	if goroutines, _ := health["goroutines"].(float64); goroutines <= 0 {
		t.Fatalf("goroutines=%v want >0", health["goroutines"])
	}
	queues, _ := health["queues"].([]any)
	if len(queues) != 1 {
		t.Fatalf("queues=%v want satu gateway queue dari snapshot", health["queues"])
	}

	empty, err := NewServer(nil, Config{})
	if err != nil {
		t.Fatal(err)
	}
	emptyHandler := empty.Handler()
	rec = doRequest(t, emptyHandler, "GET", "/healthz", "", nil)
	body = decodeBody(t, rec)
	if rec.Code != 200 || body["status"] != "ok" || body["state"] != "not_ready" {
		t.Fatalf("healthz kosong harus tetap hidup: %d %s", rec.Code, rec.Body.String())
	}
	rec = doRequest(t, emptyHandler, "GET", "/readyz", "", nil)
	body = decodeBody(t, rec)
	if rec.Code != 503 || body["state"] != "not_ready" {
		t.Fatalf("readyz kosong=%d %s", rec.Code, rec.Body.String())
	}

	// Shutdown menandai draining: liveness tetap ok di handler, kesiapan
	// menjadi not_ready dengan state draining yang eksplisit.
	if err := srv.Shutdown(context.Background()); err != nil {
		t.Fatal(err)
	}
	rec = doRequest(t, h, "GET", "/healthz", "", nil)
	body = decodeBody(t, rec)
	if rec.Code != 200 || body["state"] != "draining" || body["ready"] != false {
		t.Fatalf("healthz draining=%d %s", rec.Code, rec.Body.String())
	}
	rec = doRequest(t, h, "GET", "/readyz", "", nil)
	body = decodeBody(t, rec)
	if rec.Code != 503 || body["state"] != "draining" || body["draining"] != true {
		t.Fatalf("readyz draining=%d %s", rec.Code, rec.Body.String())
	}
}

func TestHealthPublicMinimalAndProfileGating(t *testing.T) {
	auth := StaticClientAuthenticator{Keys: []ClientKey{
		mustKey(t, "key-read", "secret-read", "tenant-a", []Scope{ScopeDiagnosticsRead}),
		mustKey(t, "key-profile", "secret-profile", "tenant-a", []Scope{ScopeDiagnosticsProfile}),
		mustKey(t, "key-none", "secret-none", "tenant-a", []Scope{ScopeModelsRead}),
	}}
	srv := newTestServer(t, &fakeChat{text: "x"}, Config{ClientAuth: auth})
	h := srv.Handler()
	bearer := func(secret string) map[string]string {
		return map[string]string{"Authorization": "Bearer " + secret}
	}

	// Publik tanpa autentikasi: hanya status/state/ready, tidak ada
	// hitungan internal.
	rec := doRequest(t, h, "GET", "/healthz", "", nil)
	if rec.Code != 200 {
		t.Fatalf("healthz publik=%d", rec.Code)
	}
	for _, leaked := range []string{"goroutines", "workers", "queues", "file_descriptors", "mappings"} {
		if strings.Contains(rec.Body.String(), leaked) {
			t.Fatalf("healthz publik membocorkan %s: %s", leaked, rec.Body.String())
		}
	}
	// Diagnostics butuh scope read.
	if rec := doRequest(t, h, "GET", "/diagnostics", "", bearer("secret-none")); rec.Code != 403 {
		t.Fatalf("diagnostics tanpa scope=%d want 403", rec.Code)
	}
	if rec := doRequest(t, h, "GET", "/diagnostics", "", bearer("secret-read")); rec.Code != 200 {
		t.Fatalf("diagnostics dengan scope=%d want 200", rec.Code)
	}
	// Profil butuh scope profile khusus, bukan sekadar read.
	if rec := doRequest(t, h, "POST", "/diagnostics/profile?kind=heap", "", bearer("secret-read")); rec.Code != 403 {
		t.Fatalf("profile dengan scope read=%d want 403", rec.Code)
	}
	if rec := doRequest(t, h, "POST", "/diagnostics/profile?kind=heap", "", nil); rec.Code != 401 {
		t.Fatalf("profile tanpa kredensial=%d want 401", rec.Code)
	}
	rec = doRequest(t, h, "POST", "/diagnostics/profile?kind=cpu&seconds=99", "", bearer("secret-profile"))
	if rec.Code != 400 {
		t.Fatalf("profile seconds berlebih=%d want 400", rec.Code)
	}
	rec = doRequest(t, h, "POST", "/diagnostics/profile?kind=heap", "", bearer("secret-profile"))
	if rec.Code != 200 || rec.Body.Len() == 0 {
		t.Fatalf("profile heap=%d len=%d", rec.Code, rec.Body.Len())
	}
	if rec.Header().Get("Cache-Control") != "no-store" {
		t.Fatalf("profile harus no-store: %q", rec.Header().Get("Cache-Control"))
	}
	if rec.Header().Get("Content-Type") != "application/octet-stream" {
		t.Fatalf("profile content-type=%q", rec.Header().Get("Content-Type"))
	}
	if rec := doRequest(t, h, "GET", "/diagnostics/profile?kind=heap", "", bearer("secret-profile")); rec.Code != 405 {
		t.Fatalf("profile GET=%d want 405", rec.Code)
	}
}

// TestRouterWorkerUtilizationSnapshot membuktikan utilisasi worker
// dilaporkan sebagai rasio sesaat dari slot terpakai terhadap maksimum.
func TestRouterWorkerUtilizationSnapshot(t *testing.T) {
	gate := &gateChat{started: make(chan struct{}, 1), gate: make(chan struct{})}
	fx := newRouterFixture(t, RouterConfig{
		Policy: PolicyLocalOnly,
		Local:  map[string]LocalBackend{"demo-model": {Chat: gate, MaxConcurrent: 2}},
	})
	done := make(chan error, 1)
	go func() {
		_, err := fx.router.Execute(context.Background(), chatReq("hi"))
		done <- err
	}()
	waitFor(t, "worker aktif=1", func() bool {
		metrics := fx.router.Metrics()
		return len(metrics.Workers) == 1 && metrics.Workers[0].Active == 1
	})
	worker := fx.router.Metrics().Workers[0]
	if worker.MaxConcurrent != 2 || worker.Utilization != 0.5 {
		t.Fatalf("worker=%+v want max=2 utilization=0.5", worker)
	}
	close(gate.gate)
	if err := <-done; err != nil {
		t.Fatalf("Execute: %v", err)
	}
}

// TestEmbedBatcherStats membuktikan ukuran batch teragregasi pada
// statistik batcher yang diekspos ke diagnostik router.
func TestEmbedBatcherStats(t *testing.T) {
	batcher, err := NewEmbedBatcher(fakeEmbed{}, BatcherConfig{MaxBatchSize: 3, Window: 0})
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	errsByItem := make([]error, 3)
	for i := 0; i < 3; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			_, errsByItem[idx] = batcher.EmbedOne(context.Background(), "x")
		}(i)
	}
	wg.Wait()
	for i, err := range errsByItem {
		if err != nil {
			t.Fatalf("EmbedOne %d: %v", i, err)
		}
	}
	stats := batcher.Stats()
	if stats.Batches != 1 || stats.Items != 3 || stats.MaxBatch != 3 || stats.Pending != 0 {
		t.Fatalf("stats=%+v want {1 3 3 0}", stats)
	}
}

// TestDiagnosticsSLOAndAlertEvaluation membuktikan definisi SLO dan
// aturan alert deployment muncul sebagai evaluasi + sinyal pada
// /diagnostics, dan konfigurasi rusak ditolak saat konstruksi server.
func TestDiagnosticsSLOAndAlertEvaluation(t *testing.T) {
	defs := []observability.SLODefinition{{
		Name: "resident_memory_budget", Kind: observability.SLOKindMemoryBudget,
		Description: "resident set against a tiny test budget",
		Component:   observability.MemoryComponentResidentSet,
		Objective:   0.9, BudgetBytes: 1,
	}}
	rules := []observability.AlertRule{{
		Name: "resident_high", SLOName: "resident_memory_budget", Warning: 0.5, Critical: 0.8,
	}}
	srv := newTestServer(t, &fakeChat{text: "x"}, Config{SLODefinitions: defs, AlertRules: rules})
	rec := doRequest(t, srv.Handler(), "GET", "/diagnostics", "", nil)
	if rec.Code != 200 {
		t.Fatalf("diagnostics=%d %s", rec.Code, rec.Body.String())
	}
	body := decodeBody(t, rec)
	slos, _ := body["slos"].([]any)
	if len(slos) != 1 {
		t.Fatalf("slos=%v want 1 evaluasi", body["slos"])
	}
	first, _ := slos[0].(map[string]any)
	if first["name"] != "resident_memory_budget" || first["state"] != "breached" {
		t.Fatalf("evaluasi=%v want breached pada budget 1 byte", first)
	}
	alerts, _ := body["alerts"].([]any)
	if len(alerts) != 1 {
		t.Fatalf("alerts=%v want 1 sinyal firing", body["alerts"])
	}
	alert, _ := alerts[0].(map[string]any)
	if alert["severity"] != "critical" || alert["state"] != "firing" {
		t.Fatalf("alert=%v want critical/firing", alert)
	}
	badCfg := Config{SLODefinitions: []observability.SLODefinition{{
		Name: "bad", Kind: observability.SLOKindErrorRate, Description: "bad",
		MetricName: "gotorch_gateway_requests_total", Objective: 1.5,
	}}}
	if _, err := NewServer(nil, badCfg); err == nil {
		t.Fatal("SLO dengan objektif di luar [0,1] harus ditolak konstruksi")
	}
}

// TestCachedFileDescriptorsRespectsTTL membuktikan hitungan FD health
// tidak dipindai ulang pada setiap snapshot di dalam TTL.
func TestCachedFileDescriptorsRespectsTTL(t *testing.T) {
	srv := newTestServer(t, &fakeChat{text: "x"}, Config{})
	srv.fdCache = observability.FDInfo{Available: true, Count: 999}
	srv.fdCachedAt = srv.now()
	srv.fdCacheSet = true
	if got := srv.cachedFileDescriptors(); got.Count != 999 {
		t.Fatalf("fd cache=%+v want nilai cache 999", got)
	}
	srv.fdCachedAt = srv.now().Add(-2 * gatewayFDCacheTTL)
	if got := srv.cachedFileDescriptors(); got.Count == 999 {
		t.Fatal("fd cache kedaluwarsa harus dihitung ulang")
	}
}
