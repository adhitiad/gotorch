package observability

import (
	"context"
	"errors"
	"math"
	"strings"
	"sync"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func testRegistry(t *testing.T, opts RegistryOptions) *Registry {
	t.Helper()
	r, err := NewRegistry(opts)
	if err != nil {
		t.Fatalf("NewRegistry: %v", err)
	}
	defs := []MetricDefinition{
		{Name: "gotorch_test_requests_total", Kind: MetricKindCounter, Description: "Test requests.", Unit: "requests", Labels: []LabelSpec{{Name: "outcome", Values: []string{"success", "error"}}}},
		{Name: "gotorch_test_queue_depth", Kind: MetricKindGauge, Description: "Test queue depth.", Unit: "items", Labels: []LabelSpec{{Name: "queue", Values: []string{"gateway"}}}},
		{Name: "gotorch_test_duration_seconds", Kind: MetricKindHistogram, Description: "Test duration.", Unit: "seconds", Labels: []LabelSpec{{Name: "outcome", Values: []string{"success", "error"}}}, Buckets: []float64{0.1, 1}},
	}
	for _, def := range defs {
		if err := r.Register(def); err != nil {
			t.Fatalf("Register %s: %v", def.Name, err)
		}
	}
	return r
}

func snapshotOf(t *testing.T, r *Registry, name string) MetricSnapshot {
	t.Helper()
	for _, ms := range r.Snapshot().Metrics {
		if ms.Name == name {
			return ms
		}
	}
	t.Fatalf("metrik %s tidak ada dalam snapshot %+v", name, r.Snapshot().Metrics)
	return MetricSnapshot{}
}

func TestRegistryRecordAndSnapshot(t *testing.T) {
	r := testRegistry(t, RegistryOptions{})
	success := map[string]string{"outcome": "success"}
	if err := r.Inc("gotorch_test_requests_total", success); err != nil {
		t.Fatal(err)
	}
	if err := r.Add("gotorch_test_requests_total", success, 2); err != nil {
		t.Fatal(err)
	}
	if err := r.SetGauge("gotorch_test_queue_depth", map[string]string{"queue": "gateway"}, 7); err != nil {
		t.Fatal(err)
	}
	if err := r.Add("gotorch_test_queue_depth", map[string]string{"queue": "gateway"}, -2); err != nil {
		t.Fatal(err)
	}
	for _, v := range []float64{0.05, 0.5, 5} {
		if err := r.Observe("gotorch_test_duration_seconds", success, v); err != nil {
			t.Fatal(err)
		}
	}
	counter := snapshotOf(t, r, "gotorch_test_requests_total")
	if counter.Value != 3 {
		t.Fatalf("counter=%v want 3", counter.Value)
	}
	gauge := snapshotOf(t, r, "gotorch_test_queue_depth")
	if gauge.Value != 5 {
		t.Fatalf("gauge=%v want 5", gauge.Value)
	}
	hist := snapshotOf(t, r, "gotorch_test_duration_seconds")
	if hist.Count != 3 || math.Abs(hist.Sum-5.55) > 1e-9 {
		t.Fatalf("hist count=%d sum=%v want 3/5.55", hist.Count, hist.Sum)
	}
	wantCounts := []uint64{1, 1, 1}
	if len(hist.BucketCounts) != len(wantCounts) {
		t.Fatalf("bucket counts=%v want %v", hist.BucketCounts, wantCounts)
	}
	for i := range wantCounts {
		if hist.BucketCounts[i] != wantCounts[i] {
			t.Fatalf("bucket counts=%v want %v", hist.BucketCounts, wantCounts)
		}
	}
	// Snapshot adalah salinan: mutasi tidak memengaruhi registry.
	counter.Labels["outcome"] = "error"
	if got := snapshotOf(t, r, "gotorch_test_requests_total").Labels["outcome"]; got != "success" {
		t.Fatalf("snapshot membocorkan mutasi pemanggil: %q", got)
	}
}

func TestRegistryRejectsBadLabelsAndKinds(t *testing.T) {
	r := testRegistry(t, RegistryOptions{})
	cases := map[string]error{
		"metrik asing":       r.Inc("gotorch_tak_ada_total", map[string]string{"outcome": "success"}),
		"label hilang":       r.Inc("gotorch_test_requests_total", map[string]string{}),
		"label ekstra":       r.Inc("gotorch_test_requests_total", map[string]string{"outcome": "success", "tenant_id": "t1"}),
		"nilai di luar enum": r.Inc("gotorch_test_requests_total", map[string]string{"outcome": "mungkin"}),
		"counter negatif":    r.Add("gotorch_test_requests_total", map[string]string{"outcome": "success"}, -1),
		"counter NaN":        r.Add("gotorch_test_requests_total", map[string]string{"outcome": "success"}, math.NaN()),
		"histogram via Add":  r.Add("gotorch_test_duration_seconds", map[string]string{"outcome": "success"}, 1),
		"gauge via Observe":  r.Observe("gotorch_test_queue_depth", map[string]string{"queue": "gateway"}, 1),
		"observe negatif":    r.Observe("gotorch_test_duration_seconds", map[string]string{"outcome": "success"}, -0.1),
	}
	for name, err := range cases {
		if err == nil {
			t.Fatalf("%s harus ditolak", name)
		}
	}
	if !errors.Is(cases["metrik asing"], ErrUnknownMetric) {
		t.Fatalf("metrik asing: %v want ErrUnknownMetric", cases["metrik asing"])
	}
	// Nilai label yang menyerupai secret tidak dikutip di pesan error.
	secretish := "prompt-secret-value"
	err := r.Inc("gotorch_test_requests_total", map[string]string{"outcome": secretish})
	if err == nil || strings.Contains(err.Error(), secretish) {
		t.Fatalf("pesan error membocorkan nilai label: %v", err)
	}
}

func TestRegistryCardinalityBound(t *testing.T) {
	r, err := NewRegistry(RegistryOptions{MaxSeries: 2})
	if err != nil {
		t.Fatal(err)
	}
	def := MetricDefinition{Name: "gotorch_test_kind_total", Kind: MetricKindCounter, Description: "By kind.", Labels: []LabelSpec{{Name: "kind", Values: []string{"a", "b", "c"}}}}
	if err := r.Register(def); err != nil {
		t.Fatal(err)
	}
	for _, kind := range []string{"a", "b"} {
		if err := r.Inc(def.Name, map[string]string{"kind": kind}); err != nil {
			t.Fatal(err)
		}
	}
	err = r.Inc(def.Name, map[string]string{"kind": "c"})
	if !errors.Is(err, ErrTooManySeries) || !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("series ketiga: %v want ErrTooManySeries+ErrResourceExhausted", err)
	}
	// Series lama tetap dapat diperbarui saat batas tercapai.
	if err := r.Inc(def.Name, map[string]string{"kind": "a"}); err != nil {
		t.Fatalf("series lama harus tetap bisa dicatat: %v", err)
	}
	stats := r.Stats()
	if stats.Series != 2 || stats.RejectedSeries != 1 || stats.MaxSeries != 2 {
		t.Fatalf("stats=%+v want series=2 rejected=1 max=2", stats)
	}
	if _, err := NewRegistry(RegistryOptions{MaxSeries: -1}); err == nil {
		t.Fatal("MaxSeries negatif harus ditolak")
	}
	if _, err := NewRegistry(RegistryOptions{MaxSeries: hardMaxSeries + 1}); err == nil {
		t.Fatal("MaxSeries di atas batas keras harus ditolak")
	}
}

func TestRegistryConcurrentIncrements(t *testing.T) {
	r := testRegistry(t, RegistryOptions{})
	labels := map[string]string{"outcome": "success"}
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 500; i++ {
				_ = r.Inc("gotorch_test_requests_total", labels)
			}
		}()
	}
	wg.Wait()
	if got := snapshotOf(t, r, "gotorch_test_requests_total").Value; got != 4000 {
		t.Fatalf("counter konkuren=%v want 4000", got)
	}
}

func TestRegistryDefaultsAndNilBehavior(t *testing.T) {
	r, err := NewRegistry(RegistryOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if err := r.RegisterDefaults(); err != nil {
		t.Fatal(err)
	}
	if err := r.RegisterDefaults(); err != nil {
		t.Fatalf("RegisterDefaults kedua harus idempoten: %v", err)
	}
	conflict := DefaultDefinitions()[0]
	conflict.Description = "Definisi berbeda."
	if err := r.Register(conflict); !errors.Is(err, ErrMetricAlreadyRegistered) {
		t.Fatalf("konflik definisi: %v want ErrMetricAlreadyRegistered", err)
	}
	if got := r.Stats().MaxSeries; got != DefaultMaxSeries {
		t.Fatalf("MaxSeries default=%d want %d", got, DefaultMaxSeries)
	}
	// Tanpa exporter: Export adalah no-op sukses.
	if err := r.Export(context.Background(), nil); err != nil {
		t.Fatalf("export tanpa exporter: %v", err)
	}
	if err := r.Export(context.Background(), NopExporter{}); err != nil {
		t.Fatalf("export NopExporter: %v", err)
	}
	called := false
	exporter := ExporterFunc(func(ctx context.Context, snap Snapshot) error {
		called = true
		return nil
	})
	cancelledCtx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := r.Export(cancelledCtx, exporter); !errors.Is(err, context.Canceled) {
		t.Fatalf("export konteks batal: %v", err)
	}
	if called {
		t.Fatal("exporter tidak boleh dipanggil dengan konteks batal")
	}
	// Registry nil: pencatatan no-op, snapshot kosong, export no-op.
	var nilReg *Registry
	if err := nilReg.Inc("gotorch_test_requests_total", map[string]string{"outcome": "success"}); err != nil {
		t.Fatalf("registry nil Inc: %v", err)
	}
	if snap := nilReg.Snapshot(); len(snap.Metrics) != 0 {
		t.Fatalf("snapshot registry nil=%+v want kosong", snap)
	}
	if err := nilReg.Export(context.Background(), exporter); err != nil || called {
		t.Fatalf("export registry nil err=%v called=%v", err, called)
	}
	// Registry nilai-nol dapat dipakai langsung.
	var zero Registry
	zeroDef := MetricDefinition{Name: "gotorch_zero_total", Kind: MetricKindCounter, Description: "Zero value counter."}
	if err := zero.Register(zeroDef); err != nil {
		t.Fatal(err)
	}
	if err := zero.Inc(zeroDef.Name, nil); err != nil {
		t.Fatal(err)
	}
}
