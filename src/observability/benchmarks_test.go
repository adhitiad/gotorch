package observability

import (
	"context"
	"io"
	"testing"
	"time"
)

func BenchmarkSpanStartEndNoRecorder(b *testing.B) {
	tracer := NewTracer(nil)
	ctx := context.Background()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_, span := tracer.Start(ctx, StageDecode)
		span.End(nil)
	}
}

func BenchmarkSpanStartEndNopRecorder(b *testing.B) {
	tracer := NewTracer(NopSpanRecorder{})
	ctx := context.Background()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_, span := tracer.Start(ctx, StageDecode)
		span.End(nil)
	}
}

func BenchmarkSpanStartEndMemoryRecorder(b *testing.B) {
	recorder, err := NewMemoryRecorder(DefaultMemorySampleCapacity)
	if err != nil {
		b.Fatal(err)
	}
	tracer := NewTracer(recorder)
	ctx := context.Background()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_, span := tracer.Start(ctx, StageDecode)
		span.End(nil)
	}
}

func BenchmarkSpanStartEndChildMemoryRecorder(b *testing.B) {
	recorder, err := NewMemoryRecorder(DefaultMemorySampleCapacity)
	if err != nil {
		b.Fatal(err)
	}
	tracer := NewTracer(recorder)
	parent, err := NewTraceContext(false)
	if err != nil {
		b.Fatal(err)
	}
	ctx, err := WithTraceContext(context.Background(), parent)
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_, span := tracer.Start(ctx, StageDecode)
		span.End(nil)
	}
}

func BenchmarkRegistryIncParallel(b *testing.B) {
	registry, err := NewRegistry(RegistryOptions{})
	if err != nil {
		b.Fatal(err)
	}
	if err := registry.RegisterDefaults(); err != nil {
		b.Fatal(err)
	}
	labels := map[string]string{"outcome": "success"}
	b.ReportAllocs()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			_ = registry.Inc("gotorch_model_load_total", labels)
		}
	})
}

func BenchmarkRegistryObserveParallel(b *testing.B) {
	registry, err := NewRegistry(RegistryOptions{})
	if err != nil {
		b.Fatal(err)
	}
	if err := registry.RegisterDefaults(); err != nil {
		b.Fatal(err)
	}
	labels := map[string]string{"outcome": "success"}
	b.ReportAllocs()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			_ = registry.Observe("gotorch_model_load_duration_seconds", labels, 0.001)
		}
	})
}

func BenchmarkLoggerRedactJSON(b *testing.B) {
	logger := &Logger{
		Sink: &JSONSink{Writer: io.Discard},
		Now:  func() time.Time { return waktuLog },
	}
	record := LogRecord{
		Level: LevelInfo, Message: "gateway.route",
		Correlation: Correlation{RequestID: "req-bench"},
		Fields: map[string]any{
			"prompt":      "SECRET BENCHMARK PROMPT SHOULD BE REDACTED EVERY TIME",
			"status":      int64(200),
			"attempt":     int64(1),
			"temperature": 0.7,
		},
	}
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		logger.Log(record)
	}
}

func BenchmarkAsyncSinkEmit(b *testing.B) {
	sink, err := NewAsyncSink(LogSinkFunc(func(LogRecord) error { return nil }), AsyncSinkConfig{Capacity: 4096})
	if err != nil {
		b.Fatal(err)
	}
	record := LogRecord{Level: LevelInfo, Message: "gateway.route", Time: waktuLog}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = sink.Emit(record)
	}
	b.StopTimer()
	if err := sink.Close(context.Background()); err != nil {
		b.Fatal(err)
	}
}
