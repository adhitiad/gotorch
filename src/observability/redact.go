package observability

import (
	"encoding/json"
	"fmt"
	"math"
	"path"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

// RedactedValue adalah penanda nilai field yang tidak boleh diteruskan.
const RedactedValue = "[REDACTED]"

// MaxFieldStringLength adalah panjang nilai string field maksimum yang
// diteruskan apa adanya. Nilai lebih panjang diganti penanda redaksi
// secara utuh (tidak dipotong, agar awalan payload tidak bocor).
const MaxFieldStringLength = 128

// RedactRecord mengembalikan salinan record yang aman dicatat secara
// default dan error bila record tidak valid struktural (level/message/
// stage/correlation rusak). Redaksi yang dilakukan:
//   - Error asal diganti ErrorCategory hasil Classify dan dikosongkan;
//     teks error tidak pernah diteruskan.
//   - Fields disaring per kunci: nama terlarang (identifier korelasi dan
//     nama top-level record) dibuang, kunci sensitif diganti penanda,
//     nilai string yang terlalu panjang, mengandung kontrol, atau tampak
//     seperti kredensial diganti penanda, path filesystem direduksi ke
//     basename, URL kehilangan query/fragment, dan semua tipe non-skalar
//     diganti penanda.
//   - Waktu kosong diisi dari jam yang diberikan internal (time.Now pada
//     panggilan publik ini).
//
// RedactRecord idempoten: record yang sudah teredaksi melewati tanpa
// perubahan berarti.
func RedactRecord(record LogRecord) (LogRecord, error) {
	return redactRecordWithClock(record, time.Now())
}

func redactRecordWithClock(record LogRecord, now time.Time) (LogRecord, error) {
	out := record
	if out.Time.IsZero() {
		out.Time = now
	}
	if out.Level == "" {
		out.Level = LevelInfo
	}
	if !out.Level.Valid() {
		return LogRecord{}, fmt.Errorf("%w: unknown log level", errs.ErrInvalidArgument)
	}
	if !validStableMessage(out.Message) {
		return LogRecord{}, fmt.Errorf("%w: log message must be a stable bounded event name", errs.ErrInvalidArgument)
	}
	if out.Component != "" && !validComponent(out.Component) {
		return LogRecord{}, fmt.Errorf("%w: invalid log component name", errs.ErrInvalidArgument)
	}
	if out.Stage != "" && !out.Stage.Valid() {
		return LogRecord{}, fmt.Errorf("%w: unknown log stage", errs.ErrInvalidArgument)
	}
	if out.Phase != "" && !out.Phase.Valid() {
		return LogRecord{}, fmt.Errorf("%w: unknown log phase", errs.ErrInvalidArgument)
	}
	if err := out.Correlation.Validate(); err != nil {
		return LogRecord{}, err
	}
	if err := out.Trace.Validate(); err != nil {
		return LogRecord{}, err
	}
	if out.ErrorCategory != "" && !out.ErrorCategory.Valid() {
		return LogRecord{}, fmt.Errorf("%w: unknown log error category", errs.ErrInvalidArgument)
	}
	if out.DurationMS < 0 {
		return LogRecord{}, fmt.Errorf("%w: log duration must not be negative", errs.ErrInvalidArgument)
	}
	if out.Error != nil {
		if out.ErrorCategory == "" || out.ErrorCategory == ErrorCategoryNone {
			out.ErrorCategory = Classify(out.Error)
		}
		out.Error = nil
	}
	if out.Phase == PhaseError || out.Phase == PhaseCancelled {
		if out.ErrorCategory == "" || out.ErrorCategory == ErrorCategoryNone {
			return LogRecord{}, fmt.Errorf("%w: failed log record requires a classified error category", errs.ErrInvalidArgument)
		}
	} else if out.Phase != "" && out.ErrorCategory != "" && out.ErrorCategory != ErrorCategoryNone {
		return LogRecord{}, fmt.Errorf("%w: non-error log record must not carry an error category", errs.ErrInvalidArgument)
	}
	out.Fields = sanitizeFields(record.Fields)
	return out, nil
}

func validStableMessage(s string) bool {
	if s == "" || len(s) > 64 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		isLetter := c >= 'a' && c <= 'z'
		isDigit := c >= '0' && c <= '9'
		switch {
		case i == 0 && !isLetter:
			return false
		case isLetter || isDigit || c == '_' || c == '.' || c == '-':
		default:
			return false
		}
	}
	return !strings.HasSuffix(s, ".")
}

func validComponent(s string) bool {
	if s == "" || len(s) > 32 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case c >= 'a' && c <= 'z':
		case i > 0 && (c >= '0' && c <= '9' || c == '_' || c == '-'):
		default:
			return false
		}
	}
	return true
}

func validFieldName(s string) bool {
	if s == "" || len(s) > 48 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case c >= 'a' && c <= 'z':
		case i > 0 && (c >= '0' && c <= '9' || c == '_'):
		default:
			return false
		}
	}
	return true
}

// isReservedFieldName menolak kunci field yang akan bertabrakan dengan
// field top-level record pada bentuk JSON rata.
func isReservedFieldName(name string) bool {
	switch name {
	case "time", "level", "msg", "message", "component", "stage", "phase",
		"correlation", "correlation_id", "corr_id", "request_id", "req_id", "session_id",
		"tenant_id", "model_id", "model_revision", "workflow_run_id",
		"distributed_run_id", "run_id", "worker_id", "trace_id", "span_id",
		"parent_span_id", "sampled", "trace", "error", "error_category",
		"has_error", "duration_ms", "duration", "fields":
		return true
	default:
		return false
	}
}

// isSensitiveFieldName melaporkan kunci yang nilainya secara default
// adalah konten payload atau kredensial dan harus selalu diredaksi.
func isSensitiveFieldName(name string) bool {
	switch name {
	case "prompt", "prompts", "completion", "completions", "content",
		"contents", "document", "documents", "document_id", "text",
		"input", "inputs", "output", "outputs", "password", "passwd",
		"secret", "secrets", "credential", "credentials", "authorization",
		"auth", "api_key", "apikey", "access_key", "access_token",
		"auth_token", "api_token", "token", "private_key", "client_secret",
		"session_token", "cookie", "set_cookie":
		return true
	}
	for _, fragment := range []string{"password", "passwd", "secret", "credential", "prompt", "completion", "private_key", "api_key", "apikey"} {
		if strings.Contains(name, fragment) {
			return true
		}
	}
	return false
}

func sanitizeFields(in map[string]any) map[string]any {
	if len(in) == 0 {
		return nil
	}
	out := make(map[string]any, len(in))
	for key, value := range in {
		if !validFieldName(key) || isReservedFieldName(key) {
			continue
		}
		if isSensitiveFieldName(key) {
			out[key] = RedactedValue
			continue
		}
		if sanitized, keep := sanitizeFieldValue(key, value); keep {
			out[key] = sanitized
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

func sanitizeFieldValue(key string, value any) (any, bool) {
	switch v := value.(type) {
	case nil:
		return nil, true
	case bool:
		return v, true
	case string:
		return sanitizeStringValue(key, v), true
	case int:
		return int64(v), true
	case int8:
		return int64(v), true
	case int16:
		return int64(v), true
	case int32:
		return int64(v), true
	case int64:
		return v, true
	case uint:
		return uint64(v), true
	case uint8:
		return uint64(v), true
	case uint16:
		return uint64(v), true
	case uint32:
		return uint64(v), true
	case uint64:
		return v, true
	case float32:
		f := float64(v)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return nil, false
		}
		return f, true
	case float64:
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, false
		}
		return v, true
	default:
		// []byte, map, slice, struct, error, dan tipe lain berpotensi
		// membawa payload yang tidak dapat diaudit oleh sanitizer ini.
		return RedactedValue, true
	}
}

func sanitizeStringValue(key, value string) string {
	switch {
	case key == "path" || key == "file" || key == "dir" || strings.HasSuffix(key, "_path"):
		// Path filesystem dapat memuat nama pengguna/secret pada
		// segmennya; hanya basename yang diteruskan, dan basename itu
		// sendiri tetap diperiksa sebelum lolos. Kedua separator
		// dinormalisasi dulu agar path Windows tetap tereduksi benar
		// pada host Linux dan sebaliknya.
		base := path.Base(strings.ReplaceAll(value, "\\", "/"))
		if len(base) > MaxFieldStringLength || !utf8.ValidString(base) || hasControl(base) || LooksSensitive(base) {
			return RedactedValue
		}
		return base
	case key == "url" || key == "uri" || strings.HasSuffix(key, "_url"):
		cleaned := sanitizeURL(value)
		if LooksSensitive(cleaned) {
			return RedactedValue
		}
		return cleaned
	default:
		if len(value) > MaxFieldStringLength || !utf8.ValidString(value) || hasControl(value) || LooksSensitive(value) {
			return RedactedValue
		}
		return value
	}
}

func sanitizeURL(value string) string {
	// Cabut query dan fragment tanpa dependensi parser penuh: keduanya
	// adalah tempat token/secret paling sering menempel. Bila nilai
	// tampak seperti URL berautentikasi, redaksi utuh oleh
	// LooksSensitive sebelum sampai sini.
	if idx := strings.IndexByte(value, '?'); idx >= 0 {
		value = value[:idx]
	}
	if idx := strings.IndexByte(value, '#'); idx >= 0 {
		value = value[:idx]
	}
	if len(value) > MaxFieldStringLength {
		return RedactedValue
	}
	return value
}

// LooksSensitive melaporkan heuristik default bahwa sebuah string tampak
// seperti kredensial/token, untuk dipakai pada nilai field yang sebetulnya
// bukan kunci sensitif. Heuristik ini sengaja konservatif: false positive
// hanya mengganti satu field log dengan penanda redaksi.
func LooksSensitive(s string) bool {
	lower := strings.ToLower(s)
	for _, marker := range []string{
		"bearer ", "password", "passwd", "secret", "credential",
		"api_key", "apikey", "authorization:", "-----begin", "private key",
	} {
		if strings.Contains(lower, marker) {
			return true
		}
	}
	if strings.HasPrefix(s, "sk-") || strings.HasPrefix(s, "AKIA") {
		return true
	}
	if strings.HasPrefix(s, "eyJ") && strings.Count(s, ".") == 2 && len(s) > 20 {
		return true
	}
	if idx := strings.Index(s, "://"); idx >= 0 {
		rest := s[idx+3:]
		if at := strings.IndexByte(rest, '@'); at > 0 && strings.Contains(rest[:at], ":") {
			return true
		}
	}
	if len(s) >= 32 {
		hasUpper, hasLower, hasDigit, allToken := false, false, false, true
		for i := 0; i < len(s); i++ {
			c := s[i]
			switch {
			case c >= 'A' && c <= 'Z':
				hasUpper = true
			case c >= 'a' && c <= 'z':
				hasLower = true
			case c >= '0' && c <= '9':
				hasDigit = true
			case c == '_' || c == '-':
			default:
				allToken = false
			}
		}
		if allToken && hasUpper && hasLower && hasDigit {
			return true
		}
	}
	return false
}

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
