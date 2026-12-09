package observability

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func seriesFixture(name string, kind MetricKind, labels map[string]string, value float64) MetricSnapshot {
	return MetricSnapshot{Name: name, Kind: kind, Labels: labels, Value: value}
}

func TestEvaluateSLOErrorRateAndLatency(t *testing.T) {
	snap := Snapshot{Metrics: []MetricSnapshot{
		seriesFixture("gotorch_gateway_requests_total", MetricKindCounter, map[string]string{"operation": "chat", "outcome": "success"}, 90),
		seriesFixture("gotorch_gateway_requests_total", MetricKindCounter, map[string]string{"operation": "chat", "outcome": "error"}, 5),
		seriesFixture("gotorch_gateway_requests_total", MetricKindCounter, map[string]string{"operation": "chat", "outcome": "cancelled"}, 100),
		seriesFixture("gotorch_gateway_requests_total", MetricKindCounter, map[string]string{"operation": "embeddings", "outcome": "error"}, 100),
	}}
	hist := MetricSnapshot{
		Name: "gotorch_gateway_request_duration_seconds", Kind: MetricKindHistogram,
		Labels: map[string]string{"operation": "chat", "outcome": "success"},
		Count:  20, Sum: 20, Unit: "seconds",
		BucketBounds: []float64{0.5, 2, 10}, BucketCounts: []uint64{10, 8, 2},
	}
	snap.Metrics = append(snap.Metrics, hist)

	errDef := SLODefinition{Name: "err", Kind: SLOKindErrorRate, Description: "errors", MetricName: "gotorch_gateway_requests_total", Labels: map[string]string{"operation": "chat"}, Objective: 0.01}
	ev := EvaluateSLO(errDef, SLOInputs{Metrics: snap})
	// cancelled tidak masuk penyebut: 5/(90+5)=0.0526 > 0.01.
	if ev.State != SLOStateBreached || ev.Value == nil || *ev.Value < 0.0526 || *ev.Value > 0.0527 {
		t.Fatalf("error rate=%+v value=%v", ev.State, ev.Value)
	}
	avgDef := SLODefinition{Name: "avg", Kind: SLOKindLatencyAvg, Description: "avg", MetricName: hist.Name, Objective: 2}
	ev = EvaluateSLO(avgDef, SLOInputs{Metrics: snap})
	if ev.State != SLOStateMet || ev.Value == nil || *ev.Value != 1.0 {
		t.Fatalf("latency avg=%+v", ev)
	}
	p95Def := SLODefinition{Name: "p95", Kind: SLOKindLatencyP95Bucket, Description: "p95", MetricName: hist.Name, Objective: 5}
	ev = EvaluateSLO(p95Def, SLOInputs{Metrics: snap})
	// Kumulatif: 10,18,20 dari 20 -> 95% tercapai di bucket bound 10.
	if ev.State != SLOStateBreached || ev.Value == nil || *ev.Value != 10 {
		t.Fatalf("p95=%+v value=%v want breached@10", ev.State, ev.Value)
	}
	// Snapshot pemanggil tidak termutasi oleh agregasi.
	if hist.BucketCounts[0] != 10 || snap.Metrics[len(snap.Metrics)-1].BucketCounts[0] != 10 {
		t.Fatal("agregasi histogram memutasi snapshot pemanggil")
	}
}

func TestEvaluateSLOHealthAndMemory(t *testing.T) {
	health, err := CollectHealth(HealthInputs{
		Ready:   true,
		Workers: WorkerCounts{Total: 4, Ready: 1, Loading: 3},
		Queues:  []QueueSnapshot{{Name: "gateway", Depth: 9, Capacity: 10}},
	})
	if err != nil {
		t.Fatal(err)
	}
	availDef := SLODefinition{Name: "avail", Kind: SLOKindWorkerAvailability, Description: "avail", Objective: 0.99}
	ev := EvaluateSLO(availDef, SLOInputs{Health: &health})
	if ev.State != SLOStateBreached || ev.Value == nil || *ev.Value != 0.25 {
		t.Fatalf("availability=%+v", ev)
	}
	satDef := SLODefinition{Name: "sat", Kind: SLOKindQueueSaturation, Description: "sat", Objective: 0.8}
	ev = EvaluateSLO(satDef, SLOInputs{Health: &health})
	if ev.State != SLOStateBreached || ev.Value == nil || *ev.Value != 0.9 {
		t.Fatalf("saturation=%+v", ev)
	}
	profile := MemoryProfile{Components: []MemoryComponent{
		{Name: MemoryComponentResidentSet, Bytes: 900, Provenance: MemoryMeasured},
		{Name: MemoryComponentKVCache, Bytes: 0, Provenance: MemoryUnavailable},
	}}
	memDef := SLODefinition{Name: "mem", Kind: SLOKindMemoryBudget, Description: "mem", Component: MemoryComponentResidentSet, Objective: 0.9, BudgetBytes: 1000}
	ev = EvaluateSLO(memDef, SLOInputs{Memory: &profile})
	if ev.State != SLOStateMet || ev.Value == nil || *ev.Value != 0.9 {
		t.Fatalf("memory=%+v want met pada batas 0.9", ev)
	}
	kvDef := memDef
	kvDef.Name = "kv"
	kvDef.Component = MemoryComponentKVCache
	ev = EvaluateSLO(kvDef, SLOInputs{Memory: &profile})
	if ev.State != SLOStateInsufficientData || ev.Value != nil {
		t.Fatalf("kv unavailable=%+v want insufficient", ev)
	}
	// Tanpa sumber sama sekali: insufficient, bukan breached.
	ev = EvaluateSLO(availDef, SLOInputs{})
	if ev.State != SLOStateInsufficientData {
		t.Fatalf("tanpa health=%+v", ev)
	}
}

func TestReferenceSLOsAndAlertsValidate(t *testing.T) {
	defs := ReferenceSLOs()
	seen := map[string]SLOKind{}
	for _, def := range defs {
		if err := def.Validate(); err != nil {
			t.Fatalf("SLO referensi %s tidak valid: %v", def.Name, err)
		}
		seen[def.Name] = def.Kind
	}
	for _, rule := range ReferenceAlertRules() {
		kind, ok := seen[rule.SLOName]
		if !ok {
			t.Fatalf("alert rule %s merujuk SLO tak dikenal", rule.Name)
		}
		if err := rule.Validate(kind); err != nil {
			t.Fatalf("alert rule %s tidak valid: %v", rule.Name, err)
		}
	}
	bad := SLODefinition{Name: "bad", Kind: SLOKindErrorRate, Description: "x", MetricName: "gotorch_x_total", Labels: map[string]string{"outcome": "error"}, Objective: 0.5}
	if err := bad.Validate(); err == nil {
		t.Fatal("error-rate dengan selektor outcome tunggal harus ditolak")
	}
	// EvaluateSLOs dengan satu definisi rusak tetap mengevaluasi sisanya.
	evals := EvaluateSLOs([]SLODefinition{bad, defs[4]}, SLOInputs{})
	if len(evals) != 2 || evals[0].State != SLOStateInsufficientData {
		t.Fatalf("evals=%+v", evals)
	}
}

func TestAlertEvaluatorPendingFiringResolved(t *testing.T) {
	defs := []SLODefinition{{Name: "sat", Kind: SLOKindQueueSaturation, Description: "sat", Objective: 0.8}}
	rules := []AlertRule{{Name: "sat_high", SLOName: "sat", Warning: 0.8, Critical: 0.95, For: 10 * time.Second}}
	now := waktuLog
	evaluator := NewAlertEvaluator(func() time.Time { return now })
	evalWith := func(v float64) []SLOEvaluation {
		return []SLOEvaluation{{Name: "sat", Kind: SLOKindQueueSaturation, State: SLOStateBreached, Value: &v, Objective: 0.8, Unit: "ratio"}}
	}
	signals, err := evaluator.Evaluate(rules, defs, evalWith(0.99))
	if err != nil || len(signals) != 1 || signals[0].State != AlertPending || signals[0].Severity != AlertCritical {
		t.Fatalf("t0 signals=%+v err=%v want pending critical", signals, err)
	}
	now = now.Add(5 * time.Second)
	signals, _ = evaluator.Evaluate(rules, defs, evalWith(0.99))
	if len(signals) != 0 {
		t.Fatalf("t+5 signals=%+v want kosong (masih pending)", signals)
	}
	now = now.Add(6 * time.Second)
	signals, _ = evaluator.Evaluate(rules, defs, evalWith(0.99))
	if len(signals) != 1 || signals[0].State != AlertFiring {
		t.Fatalf("t+11 signals=%+v want firing", signals)
	}
	signals, _ = evaluator.Evaluate(rules, defs, evalWith(0.99))
	if len(signals) != 0 {
		t.Fatalf("firing berulang=%+v want kosong", signals)
	}
	signals, _ = evaluator.Evaluate(rules, defs, evalWith(0.5))
	if len(signals) != 1 || signals[0].State != AlertResolved {
		t.Fatalf("resolved signals=%+v", signals)
	}
	signals, _ = evaluator.Evaluate(rules, defs, evalWith(0.5))
	if len(signals) != 0 {
		t.Fatalf("resolved ganda=%+v", signals)
	}
	// Rule rusak ditolak dengan error.
	badRules := []AlertRule{{Name: "bad", SLOName: "sat", Warning: 0.99, Critical: 0.8}}
	if _, err := evaluator.Evaluate(badRules, defs, evalWith(0.99)); err == nil {
		t.Fatal("ambang lower-is-better terbalik harus ditolak")
	}
}

func TestWebhookExporter(t *testing.T) {
	var gotBody []byte
	var gotAuth string
	requests := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests++
		gotBody, _ = io.ReadAll(r.Body)
		gotAuth = r.Header.Get("Authorization")
		if requests == 1 {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer srv.Close()
	exp := WebhookExporter{URL: srv.URL, Headers: map[string]string{"Authorization": "Bearer test-token"}}
	snap := Snapshot{Metrics: []MetricSnapshot{{Name: "gotorch_test_total", Kind: MetricKindCounter, Value: 3}}}
	if err := exp.Export(context.Background(), snap); err != nil {
		t.Fatalf("Export: %v", err)
	}
	if !strings.Contains(string(gotBody), "gotorch_test_total") || gotAuth != "Bearer test-token" {
		t.Fatalf("body/auth salah: %s auth=%q", gotBody, gotAuth)
	}
	if err := exp.Export(context.Background(), snap); err == nil {
		t.Fatal("status 500 harus menjadi error")
	}
	before := requests
	tiny := WebhookExporter{URL: srv.URL, MaxBytes: 8}
	if err := tiny.Export(context.Background(), snap); err == nil {
		t.Fatal("payload melebihi batas harus ditolak")
	}
	if requests != before {
		t.Fatal("payload berlebih tidak boleh mencapai server")
	}
	if err := (WebhookExporter{URL: "ftp://example.com/x"}).Export(context.Background(), snap); err == nil {
		t.Fatal("skema non-http harus ditolak")
	}
	badHeader := WebhookExporter{URL: srv.URL, Headers: map[string]string{"X-Bad": "a\r\nInjected: 1"}}
	if err := badHeader.Export(context.Background(), snap); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("header injeksi harus ditolak sebagai invalid argument: %v", err)
	}
}
