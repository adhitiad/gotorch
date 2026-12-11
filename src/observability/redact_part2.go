package observability

import (
	"encoding/json"
	"time"
)

// MarshalJSON menulis record dalam bentuk rata yang sama dengan kontrak
// log terstruktur: field top-level time/level/msg, konteks korelasi dan
// trace diratakan, Error asal tidak pernah ditulis (hanya kategorinya),
// dan Fields hasil redaksi digabung sebagai field top-level. Nilai yang
// belum teredaksi tetap disanitasi di sini agar marshal langsung pun
// tidak membocorkan teks error atau payload pada Fields.
func (r LogRecord) MarshalJSON() ([]byte, error) {
	redacted, err := redactRecordWithClock(r, time.Now())
	if err != nil {
		// Record rusak struktural tidak memiliki representasi aman;
		// marshal gagal secara eksplisit alih-alih menulis mentah.
		return nil, err
	}
	m := make(map[string]any, 12+len(redacted.Fields))
	m["time"] = redacted.Time
	m["level"] = string(redacted.Level)
	m["msg"] = redacted.Message
	if redacted.Component != "" {
		m["component"] = redacted.Component
	}
	if redacted.Stage != "" {
		m["stage"] = string(redacted.Stage)
	}
	if redacted.Phase != "" {
		m["phase"] = string(redacted.Phase)
	}
	if id := redacted.Correlation.PrimaryID(); id != "" {
		m["correlation_id"] = id
	}
	corr := redacted.Correlation
	if corr.RequestID != "" {
		m["request_id"] = corr.RequestID
	}
	if corr.SessionID != "" {
		m["session_id"] = corr.SessionID
	}
	if corr.TenantID != "" {
		m["tenant_id"] = corr.TenantID
	}
	if corr.ModelID != "" {
		m["model_id"] = corr.ModelID
	}
	if corr.ModelRevision != "" {
		m["model_revision"] = corr.ModelRevision
	}
	if corr.WorkflowRunID != "" {
		m["workflow_run_id"] = corr.WorkflowRunID
	}
	if corr.DistributedRunID != "" {
		m["distributed_run_id"] = corr.DistributedRunID
	}
	if corr.WorkerID != "" {
		m["worker_id"] = corr.WorkerID
	}
	if !redacted.Trace.IsZero() {
		m["trace_id"] = redacted.Trace.TraceID
		m["span_id"] = redacted.Trace.SpanID
		if redacted.Trace.ParentSpanID != "" {
			m["parent_span_id"] = redacted.Trace.ParentSpanID
		}
		m["sampled"] = redacted.Trace.Sampled
	}
	if redacted.ErrorCategory != "" && redacted.ErrorCategory != ErrorCategoryNone {
		m["error_category"] = string(redacted.ErrorCategory)
		m["has_error"] = true
	}
	if redacted.DurationMS > 0 {
		m["duration_ms"] = redacted.DurationMS
	}
	for key, value := range redacted.Fields {
		m[key] = value
	}
	return json.Marshal(m)
}
