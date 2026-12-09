package observability_test

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/observability"
)

func ExampleInjectPropagationHeaders() {
	c := observability.Correlation{
		CorrelationID: "0123456789abcdef0123456789abcdef",
		RequestID:     "req-1",
	}
	tc := observability.TraceContext{
		TraceID: "0123456789abcdef0123456789abcdef",
		SpanID:  "0123456789abcdef",
		Sampled: true,
	}
	h := http.Header{}
	if err := observability.InjectPropagationHeaders(h, c, tc); err != nil {
		panic(err)
	}
	fmt.Println(h.Get(observability.HeaderCorrelationID))
	fmt.Println(h.Get(observability.HeaderTraceparent))

	// Output:
	// 0123456789abcdef0123456789abcdef
	// 00-0123456789abcdef0123456789abcdef-0123456789abcdef-01
}

func ExamplePrometheusExporter() {
	registry, err := observability.NewRegistry(observability.RegistryOptions{})
	if err != nil {
		panic(err)
	}
	err = registry.Register(observability.MetricDefinition{
		Name:        "gotorch_example_requests_total",
		Kind:        observability.MetricKindCounter,
		Description: "Example requests by outcome.",
		Labels: []observability.LabelSpec{
			{Name: "outcome", Values: []string{"success"}},
		},
	})
	if err != nil {
		panic(err)
	}
	labels := map[string]string{"outcome": "success"}
	if err := registry.Inc("gotorch_example_requests_total", labels); err != nil {
		panic(err)
	}
	if err := registry.Inc("gotorch_example_requests_total", labels); err != nil {
		panic(err)
	}
	var out strings.Builder
	exporter := observability.PrometheusExporter{Writer: &out}
	if err := registry.Export(context.Background(), exporter); err != nil {
		panic(err)
	}
	fmt.Print(out.String())

	// Output:
	// # HELP gotorch_example_requests_total Example requests by outcome.
	// # TYPE gotorch_example_requests_total counter
	// gotorch_example_requests_total{outcome="success"} 2
}

func ExampleLogger_Log() {
	var out strings.Builder
	fixed := time.Date(2026, 12, 8, 0, 0, 0, 0, time.UTC)
	logger := &observability.Logger{
		Sink: &observability.JSONSink{Writer: &out},
		Now:  func() time.Time { return fixed },
	}
	logger.Log(observability.LogRecord{
		Level:   observability.LevelInfo,
		Message: "model.load",
		Fields: map[string]any{
			"outcome": "success",
			"prompt":  "SECRET PROMPT VALUE",
		},
	})
	fmt.Print(out.String())

	// Output:
	// {"level":"info","msg":"model.load","outcome":"success","prompt":"[REDACTED]","time":"2026-12-08T00:00:00Z"}
}
