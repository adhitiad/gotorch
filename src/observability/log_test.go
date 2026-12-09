package observability

import (
	"bytes"
	"errors"
	"log/slog"
	"strings"
	"testing"
	"time"
)

func TestLevelForOutcomeTable(t *testing.T) {
	cases := []struct {
		phase Phase
		cat   ErrorCategory
		want  Level
	}{
		{PhaseError, ErrorCategoryInvalidArgument, LevelWarn},
		{PhaseError, ErrorCategoryNotFound, LevelWarn},
		{PhaseError, ErrorCategoryUnauthorized, LevelWarn},
		{PhaseError, ErrorCategoryUnsupported, LevelWarn},
		{PhaseError, ErrorCategoryInternal, LevelError},
		{PhaseError, ErrorCategoryResourceExhausted, LevelError},
		{PhaseError, ErrorCategoryUnavailable, LevelError},
		{PhaseError, ErrorCategoryDeadlineExceeded, LevelError},
		{PhaseCancelled, ErrorCategoryCancelled, LevelWarn},
		{PhasePaused, ErrorCategoryNone, LevelWarn},
		{PhaseFinish, ErrorCategoryNone, LevelDebug},
		{PhaseStart, ErrorCategoryNone, LevelDebug},
	}
	for _, tc := range cases {
		if got := LevelForOutcome(tc.phase, tc.cat); got != tc.want {
			t.Fatalf("LevelForOutcome(%v,%v)=%v want %v", tc.phase, tc.cat, got, tc.want)
		}
	}
}

func TestConvertersFromEventAndSpan(t *testing.T) {
	ev := Event{
		Time: waktuLog, Stage: StageModelLoad, Phase: PhaseError,
		Correlation:   Correlation{RequestID: "req-9"},
		ErrorCategory: ErrorCategoryResourceExhausted,
	}
	rec, err := LogRecordFromEvent(ev)
	if err != nil {
		t.Fatal(err)
	}
	if rec.Level != LevelError || rec.Message != "model.load" || rec.ErrorCategory != ErrorCategoryResourceExhausted {
		t.Fatalf("event record=%+v", rec)
	}
	span := SpanRecord{
		Stage: StageDecode, Phase: PhaseFinish, ErrorCategory: ErrorCategoryNone,
		Trace:     TraceContext{TraceID: "0123456789abcdef0123456789abcdef", SpanID: "0123456789abcdef"},
		StartedAt: waktuLog, EndedAt: waktuLog.Add(1500 * time.Microsecond), Duration: 1500 * time.Microsecond,
	}
	srec, err := LogRecordFromSpan(span)
	if err != nil {
		t.Fatal(err)
	}
	if srec.Level != LevelDebug || srec.DurationMS != 1 || srec.Message != "decode" {
		t.Fatalf("span record=%+v", srec)
	}
}

func TestLoggerDropsBelowLevelAndCountsFailures(t *testing.T) {
	var buf bytes.Buffer
	logger := &Logger{
		Sink:     &JSONSink{Writer: &buf},
		MinLevel: LevelWarn,
		Now:      func() time.Time { return waktuLog },
	}
	logger.Log(LogRecord{Level: LevelInfo, Message: "model.load"})
	if buf.Len() != 0 {
		t.Fatalf("record di bawah MinLevel lolos: %s", buf.String())
	}
	logger.Log(LogRecord{Level: LevelError, Message: "model.load", ErrorCategory: ErrorCategoryInternal})
	if !strings.Contains(buf.String(), `"msg":"model.load"`) {
		t.Fatalf("record error hilang: %s", buf.String())
	}
	before := logger.Stats()
	logger.Log(LogRecord{Level: LevelInfo, Message: "pesan bebas dengan spasi SECRET"})
	if got := logger.Stats().Rejected; got != before.Rejected+1 {
		t.Fatalf("rejected=%d want %d", got, before.Rejected+1)
	}

	failing := &Logger{Sink: LogSinkFunc(func(LogRecord) error { return errors.New("disk full") })}
	failing.Log(LogRecord{Level: LevelInfo, Message: "model.load"})
	if got := failing.Stats().SinkErrors; got != 1 {
		t.Fatalf("sinkErrors=%d want 1", got)
	}
	// Sink yang panic tidak boleh merambat ke pemanggil.
	panicking := &Logger{Sink: LogSinkFunc(func(LogRecord) error { panic("sink bug") })}
	panicking.Log(LogRecord{Level: LevelInfo, Message: "model.load"})
	if got := panicking.Stats().SinkErrors; got != 1 {
		t.Fatalf("sinkErrors panic=%d want 1", got)
	}
	// Logger nil aman.
	var nilLogger *Logger
	nilLogger.Log(LogRecord{Level: LevelInfo, Message: "model.load"})
	nilLogger.LogSpan(SpanRecord{})
}

func TestSlogSinkRedactsAndFlattens(t *testing.T) {
	var buf bytes.Buffer
	sink := SlogSink{Logger: slog.New(slog.NewJSONHandler(&buf, nil))}
	record := LogRecord{
		Time:        waktuLog,
		Level:       LevelWarn,
		Message:     "tool.execute",
		Component:   "workflow",
		Correlation: Correlation{RequestID: "req-7", TenantID: "tenant-a"},
		Error:       errors.New("tool failed with password=supersecretvalue"),
		Fields:      map[string]any{"prompt": "SECRET TOOL INPUT", "attempt": int64(2)},
	}
	if err := sink.Emit(record); err != nil {
		t.Fatalf("Emit: %v", err)
	}
	out := buf.String()
	for _, needle := range []string{"supersecretvalue", "SECRET TOOL INPUT", "password="} {
		if strings.Contains(out, needle) {
			t.Fatalf("slog output membocorkan %q: %s", needle, out)
		}
	}
	for _, want := range []string{`"msg":"tool.execute"`, `"level":"WARN"`, `"request_id":"req-7"`, `"has_error":true`, `"attempt":2`, `"prompt":"[REDACTED]"`} {
		if !strings.Contains(out, want) {
			t.Fatalf("slog output kurang %s: %s", want, out)
		}
	}
	if !strings.Contains(out, `"error_category":"internal"`) {
		t.Fatalf("error_category hilang: %s", out)
	}
}

func TestSpanLogRecorderBridge(t *testing.T) {
	var buf bytes.Buffer
	logger := &Logger{Sink: &JSONSink{Writer: &buf}}
	recorder := &SpanLogRecorder{Logger: logger}
	recorder.RecordSpan(SpanRecord{
		Stage: StageRetrieval, Phase: PhaseFinish, ErrorCategory: ErrorCategoryNone,
		Correlation: Correlation{RequestID: "req-bridge"},
		StartedAt:   waktuLog, EndedAt: waktuLog.Add(time.Millisecond), Duration: time.Millisecond,
	})
	// Record tidak valid (stage kosong) dibuang tanpa goroutine panic.
	recorder.RecordSpan(SpanRecord{})
	out := buf.String()
	if !strings.Contains(out, `"msg":"retrieval"`) || !strings.Contains(out, `"request_id":"req-bridge"`) {
		t.Fatalf("bridge output=%s", out)
	}
	if strings.Count(out, "\n") != 1 {
		t.Fatalf("hanya satu record valid yang boleh lolos: %q", out)
	}
}
