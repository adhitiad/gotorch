package observability

import (
	"bytes"
	"context"
	"errors"
	"strings"
	"testing"
)

func TestWritePrometheusTextGolden(t *testing.T) {
	snap := Snapshot{Metrics: []MetricSnapshot{
		{
			Name: "gotorch_gateway_request_duration_seconds", Kind: MetricKindHistogram,
			Description: "Gateway request duration by operation and outcome.",
			Labels:      map[string]string{"operation": "chat", "outcome": "success"},
			Count:       3, Sum: 5.55,
			BucketBounds: []float64{0.1, 1}, BucketCounts: []uint64{1, 1, 1},
		},
		{
			Name: "gotorch_gateway_requests_total", Kind: MetricKindCounter,
			Description: "Gateway requests by operation and outcome.",
			Labels:      map[string]string{"outcome": "success", "operation": "chat"},
			Value:       3,
		},
	}}
	var buf bytes.Buffer
	if err := WritePrometheusText(&buf, snap); err != nil {
		t.Fatalf("WritePrometheusText: %v", err)
	}
	want := `# HELP gotorch_gateway_request_duration_seconds Gateway request duration by operation and outcome.
# TYPE gotorch_gateway_request_duration_seconds histogram
gotorch_gateway_request_duration_seconds_bucket{operation="chat",outcome="success",le="0.1"} 1
gotorch_gateway_request_duration_seconds_bucket{operation="chat",outcome="success",le="1"} 2
gotorch_gateway_request_duration_seconds_bucket{operation="chat",outcome="success",le="+Inf"} 3
gotorch_gateway_request_duration_seconds_sum{operation="chat",outcome="success"} 5.55
gotorch_gateway_request_duration_seconds_count{operation="chat",outcome="success"} 3
# HELP gotorch_gateway_requests_total Gateway requests by operation and outcome.
# TYPE gotorch_gateway_requests_total counter
gotorch_gateway_requests_total{operation="chat",outcome="success"} 3
`
	if buf.String() != want {
		t.Fatalf("teks tidak sama\ngot:\n%s\nwant:\n%s", buf.String(), want)
	}
}

func TestWritePrometheusTextEscapesAndValidates(t *testing.T) {
	snap := Snapshot{Metrics: []MetricSnapshot{{
		Name: "gotorch_test_total", Kind: MetricKindGauge,
		Description: "back\\slash and \"quote\"",
		Labels:      map[string]string{"kind": "a\"b\\c"},
		Value:       1,
	}}}
	var buf bytes.Buffer
	if err := WritePrometheusText(&buf, snap); err != nil {
		t.Fatalf("escape: %v", err)
	}
	out := buf.String()
	if !strings.Contains(out, "back\\\\slash") {
		t.Fatalf("HELP tidak di-escape: %q", out)
	}
	if !strings.Contains(out, `kind="a\"b\\c"`) {
		t.Fatalf("label tidak di-escape: %q", out)
	}
	var empty bytes.Buffer
	if err := WritePrometheusText(&empty, Snapshot{}); err != nil || empty.Len() != 0 {
		t.Fatalf("snapshot kosong: err=%v len=%d", err, empty.Len())
	}
	bad := Snapshot{Metrics: []MetricSnapshot{{
		Name: "gotorch_test_seconds", Kind: MetricKindHistogram,
		BucketBounds: []float64{1}, BucketCounts: []uint64{1},
	}}}
	var badBuf bytes.Buffer
	if err := WritePrometheusText(&badBuf, bad); err == nil {
		t.Fatal("histogram dengan counts salah harus ditolak")
	}
	if badBuf.Len() != 0 {
		t.Fatalf("tidak boleh ada penulisan parsial: %q", badBuf.String())
	}
	if err := WritePrometheusText(nil, Snapshot{}); err == nil {
		t.Fatal("writer nil harus ditolak")
	}
}

func TestPrometheusExporterAndFuncAdapter(t *testing.T) {
	var buf bytes.Buffer
	exp := PrometheusExporter{Writer: &buf}
	snap := Snapshot{Metrics: []MetricSnapshot{{Name: "gotorch_test_total", Kind: MetricKindCounter, Value: 1}}}
	if err := exp.Export(context.Background(), snap); err != nil {
		t.Fatalf("Export: %v", err)
	}
	if !strings.Contains(buf.String(), "gotorch_test_total 1") {
		t.Fatalf("output=%q", buf.String())
	}
	if err := (PrometheusExporter{}).Export(context.Background(), snap); err == nil {
		t.Fatal("writer nil harus ditolak")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := exp.Export(ctx, snap); !errors.Is(err, context.Canceled) {
		t.Fatalf("konteks batal: %v", err)
	}
	var nilFunc ExporterFunc
	if err := nilFunc.Export(context.Background(), snap); err != nil {
		t.Fatalf("ExporterFunc nil harus no-op: %v", err)
	}
}
