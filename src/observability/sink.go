package observability

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"sort"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// LogSink menerima record yang sudah (atau akan) diredaksi. Implementasi
// yang dipakai pada jalur request sinkron harus cepat; gunakan AsyncSink
// bila pengiriman berpotensi lambat. Error dari Emit tidak pernah
// diteruskan ke pemanggil Logger.Log — hanya terhitung.
type LogSink interface {
	Emit(record LogRecord) error
}

// LogSinkFunc mengadaptasi fungsi menjadi LogSink.
type LogSinkFunc func(record LogRecord) error

// Emit mengimplementasikan LogSink.
func (f LogSinkFunc) Emit(record LogRecord) error {
	if f == nil {
		return nil
	}
	return f(record)
}

// NopLogSink membuang semua record.
type NopLogSink struct{}

// Emit mengimplementasikan LogSink dengan no-op.
func (NopLogSink) Emit(LogRecord) error { return nil }

// SyncSink meredaksi lalu meneruskan ke sink berikutnya pada goroutine
// pemanggil, mengembalikan error sink apa adanya. Ini adalah fallback
// sinkron eksplisit: hanya aman untuk sink yang cepat dan tidak
// memblokir, karena penundaan sink langsung menekan pemanggil.
type SyncSink struct {
	Next LogSink
}

// Emit mengimplementasikan LogSink.
func (s SyncSink) Emit(record LogRecord) error {
	if s.Next == nil {
		return nil
	}
	redacted, err := RedactRecord(record)
	if err != nil {
		return err
	}
	return s.Next.Emit(redacted)
}

// JSONSink menulis satu record JSON per baris ke Writer milik aplikasi.
// Setiap record diredaksi terlebih dahulu dan marshalled melalui
// LogRecord.MarshalJSON yang datar, lalu ditulis sebagai satu Write di
// bawah kunci sink agar baris antar-goroutine tidak saling menyisip.
type JSONSink struct {
	Writer io.Writer

	mu sync.Mutex
}

// Emit mengimplementasikan LogSink.
func (s *JSONSink) Emit(record LogRecord) error {
	if s == nil || s.Writer == nil {
		return fmt.Errorf("%w: nil JSON log writer", errs.ErrInvalidArgument)
	}
	redacted, err := RedactRecord(record)
	if err != nil {
		return err
	}
	data, err := json.Marshal(redacted)
	if err != nil {
		return err
	}
	data = append(data, '\n')
	s.mu.Lock()
	defer s.mu.Unlock()
	_, err = s.Writer.Write(data)
	return err
}

// SlogSink meneruskan record teredaksi ke *slog.Logger milik aplikasi
// dengan atribut datar sesuai kontrak field log. Error asal tidak pernah
// menjadi atribut; hanya error_category dan has_error yang diteruskan.
type SlogSink struct {
	Logger   *slog.Logger
	MinLevel Level
}

// Emit mengimplementasikan LogSink.
func (s SlogSink) Emit(record LogRecord) error {
	if s.Logger == nil {
		return fmt.Errorf("%w: nil slog logger", errs.ErrInvalidArgument)
	}
	redacted, err := RedactRecord(record)
	if err != nil {
		return err
	}
	if redacted.Level.priority() < s.MinLevel.priority() {
		return nil
	}
	s.Logger.Log(context.Background(), redacted.Level.slogLevel(), redacted.Message, recordAttrs(redacted)...)
	return nil
}

// recordAttrs membangun atribut slog datar dari record yang sudah
// teredaksi: konteks korelasi/trace sebagai field lepas, lalu Fields
// terurut nama kunci.
func recordAttrs(redacted LogRecord) []any {
	attrs := make([]any, 0, 8+len(redacted.Fields))
	if redacted.Component != "" {
		attrs = append(attrs, "component", redacted.Component)
	}
	if redacted.Stage != "" {
		attrs = append(attrs, "stage", string(redacted.Stage))
	}
	if redacted.Phase != "" {
		attrs = append(attrs, "phase", string(redacted.Phase))
	}
	if id := redacted.Correlation.PrimaryID(); id != "" {
		attrs = append(attrs, "correlation_id", id)
	}
	corr := redacted.Correlation
	for _, pair := range [][2]string{
		{"request_id", corr.RequestID},
		{"session_id", corr.SessionID},
		{"tenant_id", corr.TenantID},
		{"model_id", corr.ModelID},
		{"model_revision", corr.ModelRevision},
		{"workflow_run_id", corr.WorkflowRunID},
		{"distributed_run_id", corr.DistributedRunID},
		{"worker_id", corr.WorkerID},
	} {
		if pair[1] != "" {
			attrs = append(attrs, pair[0], pair[1])
		}
	}
	if !redacted.Trace.IsZero() {
		attrs = append(attrs, "trace_id", redacted.Trace.TraceID, "span_id", redacted.Trace.SpanID)
		if redacted.Trace.ParentSpanID != "" {
			attrs = append(attrs, "parent_span_id", redacted.Trace.ParentSpanID)
		}
		attrs = append(attrs, "sampled", redacted.Trace.Sampled)
	}
	if redacted.ErrorCategory != "" && redacted.ErrorCategory != ErrorCategoryNone {
		attrs = append(attrs, "has_error", true, "error_category", string(redacted.ErrorCategory))
	}
	if redacted.DurationMS > 0 {
		attrs = append(attrs, "duration_ms", redacted.DurationMS)
	}
	if len(redacted.Fields) > 0 {
		keys := make([]string, 0, len(redacted.Fields))
		for key := range redacted.Fields {
			keys = append(keys, key)
		}
		sort.Strings(keys)
		for _, key := range keys {
			attrs = append(attrs, key, redacted.Fields[key])
		}
	}
	return attrs
}
