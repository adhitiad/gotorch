package observability

import (
	"context"
	"errors"
	"math"
	"net/http"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// Regresi review: panggilan salah-jenis tidak boleh membuat series baru
// (ia mengonsumsi kardinalitas dan muncul sebagai series nol palsu).
func TestRegistryWrongKindCreatesNoSeries(t *testing.T) {
	r := testRegistry(t, RegistryOptions{})
	err := r.Observe("gotorch_test_requests_total", map[string]string{"outcome": "success"}, 1)
	if err == nil {
		t.Fatal("Observe pada counter harus ditolak")
	}
	err = r.SetGauge("gotorch_test_requests_total", map[string]string{"outcome": "success"}, 1)
	if err == nil {
		t.Fatal("SetGauge pada counter harus ditolak")
	}
	err = r.Add("gotorch_test_duration_seconds", map[string]string{"outcome": "success"}, 1)
	if err == nil {
		t.Fatal("Add pada histogram harus ditolak")
	}
	if got := r.Stats().Series; got != 0 {
		t.Fatalf("series tercipta dari panggilan salah-jenis: %d want 0", got)
	}
}

// Regresi review: nilai counter/gauge/sum histogram yang meluap ke Inf
// ditolak tanpa mengubah nilai yang ada.
func TestRegistryOverflowRejected(t *testing.T) {
	r := testRegistry(t, RegistryOptions{})
	labels := map[string]string{"outcome": "success"}
	if err := r.Add("gotorch_test_requests_total", labels, math.MaxFloat64); err != nil {
		t.Fatal(err)
	}
	if err := r.Add("gotorch_test_requests_total", labels, math.MaxFloat64); err == nil {
		t.Fatal("counter kedua harus ditolak sebagai overflow")
	}
	if got := snapshotOf(t, r, "gotorch_test_requests_total").Value; got != math.MaxFloat64 {
		t.Fatalf("counter=%v want tetap MaxFloat64", got)
	}
	if err := r.Observe("gotorch_test_duration_seconds", labels, math.MaxFloat64); err != nil {
		t.Fatal(err)
	}
	if err := r.Observe("gotorch_test_duration_seconds", labels, math.MaxFloat64); err == nil {
		t.Fatal("sum histogram kedua harus ditolak sebagai overflow")
	}
	hist := snapshotOf(t, r, "gotorch_test_duration_seconds")
	if hist.Count != 1 || hist.Sum != math.MaxFloat64 {
		t.Fatalf("hist=%+v want count1 sum MaxFloat64", hist)
	}
}

// Regresi review: registrasi ulang dengan urutan nilai label berbeda
// adalah definisi yang sama secara semantik dan harus diterima.
func TestRegistryReRegisterReorderedLabelValues(t *testing.T) {
	r, err := NewRegistry(RegistryOptions{})
	if err != nil {
		t.Fatal(err)
	}
	def := MetricDefinition{
		Name: "gotorch_reorder_total", Kind: MetricKindCounter, Description: "reorder",
		Labels: []LabelSpec{{Name: "outcome", Values: []string{"success", "error"}}},
	}
	if err := r.Register(def); err != nil {
		t.Fatal(err)
	}
	def.Labels[0].Values = []string{"error", "success"}
	if err := r.Register(def); err != nil {
		t.Fatalf("registrasi ulang berbeda urutan nilai: %v", err)
	}
}

// Regresi review: panic recorder tidak boleh merambat dari Span.End.
func TestSpanEndRecoversRecorderPanic(t *testing.T) {
	tracer := NewTracer(SpanRecorderFunc(func(SpanRecord) { panic("recorder bug") }))
	_, span := tracer.Start(context.Background(), StageDecode)
	span.End(nil) // tidak boleh panic
	if got := tracer.Panics(); got != 1 {
		t.Fatalf("panics=%d want 1", got)
	}
	span.End(nil)
	if got := tracer.Panics(); got != 1 {
		t.Fatalf("panics setelah End kedua=%d want tetap 1 (idempoten)", got)
	}
}

// Regresi review: snapshot dengan keluarga metrik tak konsisten
// (jenis atau bucket berbeda untuk nama sama) ditolak exporter teks.
func TestPrometheusTextRejectsInconsistentFamily(t *testing.T) {
	badKind := Snapshot{Metrics: []MetricSnapshot{
		{Name: "gotorch_mixed_total", Kind: MetricKindCounter, Value: 1},
		{Name: "gotorch_mixed_total", Kind: MetricKindGauge, Value: 2},
	}}
	var buf strings.Builder
	if err := WritePrometheusText(&buf, badKind); err == nil {
		t.Fatal("keluarga dengan jenis campuran harus ditolak")
	}
	badBuckets := Snapshot{Metrics: []MetricSnapshot{
		{Name: "gotorch_hist_seconds", Kind: MetricKindHistogram, BucketBounds: []float64{1}, BucketCounts: []uint64{1, 0}},
		{Name: "gotorch_hist_seconds", Kind: MetricKindHistogram, BucketBounds: []float64{2}, BucketCounts: []uint64{1, 0}},
	}}
	if err := WritePrometheusText(&buf, badBuckets); err == nil {
		t.Fatal("keluarga histogram dengan bucket berbeda harus ditolak")
	}
}

// Regresi review: inject dengan nilai kosong membersihkan header basi
// pada http.Header yang dipakai ulang.
func TestInjectPropagationClearsStaleHeaders(t *testing.T) {
	h := http.Header{}
	h.Set(HeaderCorrelationID, "lama")
	h.Set(HeaderRequestID, "req-lama")
	h.Set(HeaderTraceparent, "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01")
	if err := InjectPropagationHeaders(h, Correlation{}, TraceContext{}); err != nil {
		t.Fatal(err)
	}
	if h.Get(HeaderCorrelationID) != "" || h.Get(HeaderRequestID) != "" || h.Get(HeaderTraceparent) != "" {
		t.Fatalf("header basi tidak dibersihkan: %v", h)
	}
}

// Regresi review: path Windows direduksi ke basename dengan benar
// bahkan pada host Linux (separator dinormalisasi).
func TestRedactWindowsPathBasename(t *testing.T) {
	out, err := RedactRecord(LogRecord{
		Time: waktuLog, Level: LevelInfo, Message: "model.load",
		Fields: map[string]any{"win_path": `C:\Users\alice\secret\file.txt`},
	})
	if err != nil {
		t.Fatal(err)
	}
	if out.Fields["win_path"] != "file.txt" {
		t.Fatalf("win_path=%v want file.txt", out.Fields["win_path"])
	}
}

// Regresi review: histogram SLO dengan bucket tak serasi antar-series
// yang cocok dinyatakan insufficient, bukan diagregasi sebagian.
func TestSLOHistogramMismatchedBucketsInsufficient(t *testing.T) {
	snap := Snapshot{Metrics: []MetricSnapshot{
		{Name: "gotorch_latency_seconds", Kind: MetricKindHistogram, Labels: map[string]string{"outcome": "success"}, Count: 10, Sum: 10, BucketBounds: []float64{1}, BucketCounts: []uint64{10, 0}},
		{Name: "gotorch_latency_seconds", Kind: MetricKindHistogram, Labels: map[string]string{"outcome": "error"}, Count: 10, Sum: 10, BucketBounds: []float64{2}, BucketCounts: []uint64{10, 0}},
	}}
	def := SLODefinition{Name: "lat", Kind: SLOKindLatencyAvg, Description: "lat", MetricName: "gotorch_latency_seconds", Objective: 5}
	ev := EvaluateSLO(def, SLOInputs{Metrics: snap})
	if ev.State != SLOStateInsufficientData {
		t.Fatalf("mismatched buckets=%+v want insufficient_data", ev)
	}
}

// Regresi review: sampler nilai-nol tidak panic.
func TestMemorySamplerZeroValueSafe(t *testing.T) {
	var sampler MemorySampler
	profile := sampler.Sample()
	if err := profile.Validate(); err != nil {
		t.Fatalf("profil sampler nol tidak valid: %v", err)
	}
	if got := sampler.Stats().Stored; got != 0 {
		t.Fatalf("stored=%d want 0 pada sampler nol", got)
	}
}

// Regresi review: hitungan worker per-state tidak boleh melebihi total.
func TestHealthWorkerCountsExceedTotalRejected(t *testing.T) {
	if _, err := CollectHealth(HealthInputs{Ready: true, Workers: WorkerCounts{Total: 1, Ready: 2}}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("err=%v want ErrInvalidArgument", err)
	}
}

// Regresi review: pointer memori negatif dari pemilik ditolak, bukan
// diam-diam menjadi unavailable.
func TestCollectMemoryProfileRejectsNegativePointers(t *testing.T) {
	if _, err := CollectMemoryProfile(MemoryInputs{ResidentSetBytes: int64ptr(-1)}); err == nil {
		t.Fatal("RSS negatif harus ditolak")
	}
	if _, err := CollectMemoryProfile(MemoryInputs{VirtualSizeBytes: int64ptr(-1)}); err == nil {
		t.Fatal("virtual negatif harus ditolak")
	}
}
