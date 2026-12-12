package observability

import (
	"fmt"
	"testing"
	"time"
)

// Regression sesi bug-hunt 2026-12-12 (domain kecil #7-#10/#26).

func TestAsyncSinkHugeCapacityRejected(t *testing.T) {
	if _, err := NewAsyncSink(NopLogSink{}, AsyncSinkConfig{Capacity: 1 << 60}); err == nil {
		t.Fatal("Capacity raksasa harus ditolak, bukan panic alokasi channel")
	}
}

func TestRegistryNegativeCounterCreatesNoPhantomSeries(t *testing.T) {
	r, err := NewRegistry(RegistryOptions{MaxSeries: 4})
	if err != nil {
		t.Fatalf("NewRegistry: %v", err)
	}
	def := MetricDefinition{Name: "gotorch_bughunt_requests_total", Kind: MetricKindCounter, Description: "test", Labels: []LabelSpec{{Name: "kind", Values: []string{"a", "b", "c"}}}}
	if err := r.Register(def); err != nil {
		t.Fatalf("Register: %v", err)
	}
	if err := r.Add(def.Name, map[string]string{"kind": "a"}, -1); err == nil {
		t.Fatal("delta negatif pada counter harus ditolak")
	}
	r.mu.Lock()
	series := len(r.series)
	r.mu.Unlock()
	if series != 0 {
		t.Fatalf("series phantom=%d, want 0", series)
	}
}

func TestAlertEvaluatorSweepsRemovedRules(t *testing.T) {
	defs := []SLODefinition{{Name: "sat", Kind: SLOKindQueueSaturation, Description: "sat", Objective: 0.8}}
	rules := []AlertRule{{Name: "sat_high", SLOName: "sat", Warning: 0.8, Critical: 0.95, For: 10 * time.Second}}
	now := waktuLog
	evaluator := NewAlertEvaluator(func() time.Time { return now })
	evalWith := func(v float64) []SLOEvaluation {
		return []SLOEvaluation{{Name: "sat", Kind: SLOKindQueueSaturation, State: SLOStateBreached, Value: &v, Objective: 0.8, Unit: "ratio"}}
	}
	if _, err := evaluator.Evaluate(rules, defs, evalWith(0.99)); err != nil {
		t.Fatalf("Evaluate awal: %v", err)
	}
	// Rule dihapus dari daftar: entri active harus dibersihkan.
	if _, err := evaluator.Evaluate(nil, defs, evalWith(0.99)); err != nil {
		t.Fatalf("Evaluate tanpa rule: %v", err)
	}
	evaluator.mu.Lock()
	active := len(evaluator.active)
	evaluator.mu.Unlock()
	if active != 0 {
		t.Fatalf("active=%d sesudah rule dihapus, want 0", active)
	}
	// Rule ditambah lagi: timer mulai dari nol (pending baru), bukan
	// mempromosikan timer basi menjadi firing.
	now = now.Add(time.Hour)
	signals, err := evaluator.Evaluate(rules, defs, evalWith(0.99))
	if err != nil || len(signals) != 1 || signals[0].State != AlertPending {
		t.Fatalf("signals=%+v err=%v, want pending baru", signals, err)
	}
}

func TestCollectHealthSaturatedTruncatedQueueDegrades(t *testing.T) {
	var queues []QueueSnapshot
	for i := 0; i < 40; i++ {
		name := fmt.Sprintf("q%02d", i)
		q := QueueSnapshot{Name: name, Depth: 0, Capacity: 10}
		if i == 39 {
			// Nama alfabetis terakhir terpotong dari 32 pertama.
			q.Name = "zz_saturated"
			q.Depth = 10
		}
		queues = append(queues, q)
	}
	snap, err := CollectHealth(HealthInputs{Ready: true, Queues: queues})
	if err != nil {
		t.Fatalf("CollectHealth: %v", err)
	}
	if !snap.Degraded {
		t.Fatal("antrean saturated yang terpotong harus tetap menurunkan status")
	}
	if snap.TruncatedQueues != 8 {
		t.Fatalf("TruncatedQueues=%d, want 8", snap.TruncatedQueues)
	}
}

func TestHealthWorkerCountsMustSumToTotal(t *testing.T) {
	snap := HealthSnapshot{
		CollectedAt: waktuLog,
		Liveness:    LivenessAlive,
		Readiness:   ReadinessReady,
		State:       HealthStateHealthy,
		Reason:      HealthReasonOK,
		Workers:     WorkerCounts{Total: 10, Ready: 10, Loading: 10},
	}
	if err := snap.Validate(); err == nil {
		t.Fatal("WorkerCounts yang tidak menjumlah ke Total harus ditolak")
	}
}
