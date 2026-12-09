package observability

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"
)

// TestSamplingRecorderEnforcesSampledFlag membuktikan sampling ditegakkan
// oleh SamplingSpanRecorder: span unsampled terbuang terhitung, span
// sampled diteruskan, dan pewarisan flag dari konteks induk utuh.
func TestSamplingRecorderEnforcesSampledFlag(t *testing.T) {
	memory, err := NewMemoryRecorder(16)
	if err != nil {
		t.Fatal(err)
	}
	sampling := &SamplingSpanRecorder{Next: memory}
	tracer := NewTracer(sampling)
	for _, sampled := range []bool{false, true, false, true} {
		root, err := NewTraceContext(sampled)
		if err != nil {
			t.Fatal(err)
		}
		ctx, err := WithTraceContext(context.Background(), root)
		if err != nil {
			t.Fatal(err)
		}
		_, span := tracer.Start(ctx, StageDecode)
		if span.Trace().Sampled != sampled {
			t.Fatalf("sampled child=%v want %v (warisan flag)", span.Trace().Sampled, sampled)
		}
		span.End(nil)
	}
	if got := sampling.Stats().Dropped; got != 2 {
		t.Fatalf("dropped=%d want 2 span unsampled", got)
	}
	records := memory.Snapshot()
	if len(records) != 2 {
		t.Fatalf("records=%d want 2 span sampled", len(records))
	}
	for _, rec := range records {
		if !rec.Trace.Sampled {
			t.Fatalf("span unsampled lolos sampling recorder: %+v", rec.Trace)
		}
	}
}

// TestExporterFailureDoesNotCorruptRegistry membuktikan kegagalan
// exporter tidak merusak pencatatan metrik berikutnya.
func TestExporterFailureDoesNotCorruptRegistry(t *testing.T) {
	registry, err := NewRegistry(RegistryOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if err := registry.RegisterDefaults(); err != nil {
		t.Fatal(err)
	}
	labels := map[string]string{"outcome": "success"}
	if err := registry.Inc("gotorch_model_load_total", labels); err != nil {
		t.Fatal(err)
	}
	boom := errors.New("exporter unavailable")
	failing := ExporterFunc(func(context.Context, Snapshot) error { return boom })
	if err := registry.Export(context.Background(), failing); !errors.Is(err, boom) {
		t.Fatalf("Export err=%v want boom diteruskan apa adanya", err)
	}
	if err := registry.Inc("gotorch_model_load_total", labels); err != nil {
		t.Fatalf("pencatatan setelah kegagalan exporter: %v", err)
	}
	snap := registry.Snapshot()
	found := 0.0
	for _, ms := range snap.Metrics {
		if ms.Name == "gotorch_model_load_total" {
			found = ms.Value
		}
	}
	if found != 2 {
		t.Fatalf("counter setelah kegagalan=%v want 2", found)
	}
	// Writer yang error juga tidak merusak registry melalui PrometheusExporter.
	reg2, _ := NewRegistry(RegistryOptions{})
	_ = reg2.Register(MetricDefinition{Name: "gotorch_test_total", Kind: MetricKindCounter, Description: "test"})
	_ = reg2.Inc("gotorch_test_total", nil)
	if err := reg2.Export(context.Background(), PrometheusExporter{Writer: failingWriter{}}); err == nil {
		t.Fatal("export ke writer gagal harus error")
	}
	if got := reg2.Snapshot().Metrics[0].Value; got != 1 {
		t.Fatalf("counter setelah writer gagal=%v want 1", got)
	}
}

type failingWriter struct{}

func (failingWriter) Write([]byte) (int, error) { return 0, errors.New("disk full") }

// TestRegistrySaturationUnderLoad membuktikan batas kardinalitas tetap
// utuh di bawah pencatatan konkuren dari banyak nilai label: jumlah
// series tidak pernah melebihi maksimum dan penolakan terhitung.
func TestRegistrySaturationUnderLoad(t *testing.T) {
	registry, err := NewRegistry(RegistryOptions{MaxSeries: 32})
	if err != nil {
		t.Fatal(err)
	}
	values := make([]string, 0, 64)
	for i := 0; i < 64; i++ {
		values = append(values, fmt.Sprintf("v%02d", i))
	}
	def := MetricDefinition{
		Name: "gotorch_saturation_total", Kind: MetricKindCounter, Description: "saturation test",
		Labels: []LabelSpec{{Name: "kind", Values: values}},
	}
	if err := registry.Register(def); err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(offset int) {
			defer wg.Done()
			for i := 0; i < 200; i++ {
				_ = registry.Inc(def.Name, map[string]string{"kind": values[(i+offset)%len(values)]})
			}
		}(g)
	}
	wg.Wait()
	stats := registry.Stats()
	if stats.Series != 32 {
		t.Fatalf("series=%d want tepat di batas 32", stats.Series)
	}
	if stats.RejectedSeries == 0 {
		t.Fatal("penolakan series berlebih harus terhitung")
	}
	if got := len(registry.Snapshot().Metrics); got != 32 {
		t.Fatalf("snapshot series=%d want 32", got)
	}
}

// TestAsyncShutdownFlushRedactedLog adalah uji akhir ke akhir T21.3/T21.7:
// record yang mengandung secret melewati Logger -> AsyncSink -> JSONSink,
// Close menguras antrean, dan output disk tidak mengandung secret.
func TestAsyncShutdownFlushRedactedLog(t *testing.T) {
	var buf bytes.Buffer
	asyncSink, err := NewAsyncSink(&JSONSink{Writer: &buf}, AsyncSinkConfig{Capacity: 8})
	if err != nil {
		t.Fatal(err)
	}
	logger := &Logger{Sink: asyncSink, Now: func() time.Time { return waktuLog }}
	logger.Log(LogRecord{
		Level: LevelInfo, Message: "gateway.route",
		Correlation: Correlation{RequestID: "req-shutdown"},
		Error:       errors.New("upstream secret-token-value exploded"),
		Fields: map[string]any{
			"prompt": "SECRET PROMPT AT SHUTDOWN",
			"status": int64(200),
		},
	})
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := asyncSink.Close(ctx); err != nil {
		t.Fatalf("Close: %v", err)
	}
	out := buf.String()
	if strings.Contains(out, "SECRET PROMPT") || strings.Contains(out, "secret-token-value") {
		t.Fatalf("log setelah shutdown membocorkan secret: %s", out)
	}
	if !strings.Contains(out, `"prompt":"[REDACTED]"`) || !strings.Contains(out, `"error_category":"internal"`) {
		t.Fatalf("output flush tidak lengkap: %s", out)
	}
	if stats := asyncSink.Stats(); stats.Delivered != 1 {
		t.Fatalf("delivered=%d want 1 setelah Close menguras", stats.Delivered)
	}
}
