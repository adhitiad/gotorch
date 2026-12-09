// Package observability mendefinisikan model korelasi telemetry, taksonomi
// event lifecycle, kategori error stabil, dan propagasi trace context untuk
// runtime GoTorch (T21.0/P25-001).
//
// Paket ini hanya mendefinisikan kontrak data dan validasinya. Paket ini
// tidak membuka jaringan, tidak membaca environment, tidak memasang sink
// global, dan tidak pernah membawa prompt, completion, isi dokumen, atau
// payload tool: seluruh field adalah identifier terbatas atau metadata
// terukur. Nilai nol (correlation kosong dan trace context kosong) adalah
// konfigurasi lokal yang valid; runtime tetap berfungsi penuh tanpa
// exporter atau collector apa pun.
package observability

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

// Batas panjang identifier telemetry. Request, session, tenant, dan revisi
// model mengikuti kontrak gateway/inspect yang sudah ada (128 byte).
// Worker dan run memakai 256 byte agar identity terdistribusi/workflow
// yang sah menurut kontrak pemiliknya tetap dapat dicatat apa adanya.
const (
	MaxIDLength         = 128
	MaxExtendedIDLength = 256
)

// Correlation adalah himpunan identifier yang mengikuti satu operasi logis
// lintas stage runtime, proses, dan worker tanpa bergantung pada konten
// payload. Setiap field bersifat opsional; field kosong berarti dimensi
// tersebut tidak berlaku untuk operasi ini (misalnya run workflow kosong
// pada request inference langsung).
//
// Sumber kebenaran tiap field tetap milik paket pemiliknya: RequestID dari
// gateway, SessionID dari sesi routing/inference, TenantID hanya dari
// batas autentikasi terpercaya, ModelID/ModelRevision dari descriptor
// model/worker, WorkflowRunID dari workflow engine, dan
// DistributedRunID/WorkerID dari identity terdistribusi. Correlation hanya
// membawa salinan terbatas untuk pencatatan; validasi di sini tidak
// melemahkan validasi yang lebih ketat di paket pemilik.
type Correlation struct {
	// CorrelationID adalah identifier ujung-ke-ujung satu operasi logis.
	// Formatnya sama dengan correlation ID paket inspect (128-bit heks).
	CorrelationID string `json:"correlation_id,omitempty"`
	// RequestID mengikuti satu request klien/serving.
	RequestID string `json:"request_id,omitempty"`
	// SessionID mengikuti afinita sesi percakapan/routing.
	SessionID string `json:"session_id,omitempty"`
	// TenantID adalah tenant terterauntik pemilik operasi. Field ini
	// hanya boleh diisi dari konteks identitas terpercaya, tidak pernah
	// dari header klien yang belum terautentikasi.
	TenantID string `json:"tenant_id,omitempty"`
	// ModelID dan ModelRevision mengidentifikasi artefak persis yang
	// melayani operasi.
	ModelID       string `json:"model_id,omitempty"`
	ModelRevision string `json:"model_revision,omitempty"`
	// WorkflowRunID mengikuti satu run workflow/agent bila operasi
	// berasal dari engine workflow.
	WorkflowRunID string `json:"workflow_run_id,omitempty"`
	// DistributedRunID adalah run terdistribusi pemilik worker yang
	// melayani operasi (berbeda dari WorkflowRunID).
	DistributedRunID string `json:"distributed_run_id,omitempty"`
	// WorkerID mengidentifikasi worker yang benar-benar mengeksekusi
	// stage operasi; "local" untuk eksekutor lokal gateway.
	WorkerID string `json:"worker_id,omitempty"`
}

// Validate memeriksa korelasi aman untuk dipakai sebagai field log/metrik
// terstruktur: panjang terbatas per field, UTF-8 valid, tanpa spasi di
// awal/akhir, dan tanpa karakter kontrol (pengaman injeksi baris log).
// Field kosong valid. Nilai yang ditolak tidak pernah dikutip di dalam
// pesan error.
func (c Correlation) Validate() error {
	fields := []struct {
		name  string
		value string
		max   int
	}{
		{"correlation ID", c.CorrelationID, MaxIDLength},
		{"request ID", c.RequestID, MaxIDLength},
		{"session ID", c.SessionID, MaxIDLength},
		{"tenant ID", c.TenantID, MaxIDLength},
		{"model ID", c.ModelID, MaxIDLength},
		{"model revision", c.ModelRevision, MaxIDLength},
		{"workflow run ID", c.WorkflowRunID, MaxExtendedIDLength},
		{"distributed run ID", c.DistributedRunID, MaxExtendedIDLength},
		{"worker ID", c.WorkerID, MaxExtendedIDLength},
	}
	for _, f := range fields {
		if err := validateOptionalID(f.value, f.name, f.max); err != nil {
			return err
		}
	}
	return nil
}

func validateOptionalID(value, field string, max int) error {
	if value == "" {
		return nil
	}
	if len(value) > max {
		return fmt.Errorf("%w: %s exceeds %d bytes", errs.ErrInvalidArgument, field, max)
	}
	if !utf8.ValidString(value) {
		return fmt.Errorf("%w: %s is not valid UTF-8", errs.ErrInvalidArgument, field)
	}
	if strings.TrimSpace(value) != value {
		return fmt.Errorf("%w: %s has leading or trailing space", errs.ErrInvalidArgument, field)
	}
	for _, r := range value {
		if unicode.IsControl(r) {
			return fmt.Errorf("%w: %s contains a control character", errs.ErrInvalidArgument, field)
		}
	}
	return nil
}

// IsZero melaporkan korelasi tidak membawa dimensi apa pun.
func (c Correlation) IsZero() bool { return c == Correlation{} }

// PrimaryID adalah identifier fallback untuk field correlation_id pada log
// bila umbrella CorrelationID belum ditetapkan: CorrelationID, lalu
// RequestID, lalu SessionID. String kosong berarti tidak ada korelasi.
func (c Correlation) PrimaryID() string {
	switch {
	case c.CorrelationID != "":
		return c.CorrelationID
	case c.RequestID != "":
		return c.RequestID
	default:
		return c.SessionID
	}
}

// NewCorrelationID membuat correlation ID acak 128-bit dalam bentuk
// heksadesimal; format dan batasnya kompatibel dengan
// inspect.ValidateCorrelationID.
func NewCorrelationID() (string, error) {
	for {
		var buf [16]byte
		if _, err := rand.Read(buf[:]); err != nil {
			return "", fmt.Errorf("generate correlation ID: %w", err)
		}
		id := hex.EncodeToString(buf[:])
		if !isAllZeroHex(id) {
			return id, nil
		}
	}
}

// TraceContext adalah konteks trace W3C versi 00 yang minimal: trace ID,
// span ID saat ini, span ID induk, dan flag sampled. Trace context nol
// berarti tidak ada tracing aktif; itu konfigurasi lokal yang valid dan
// tidak memerlukan collector eksternal.
type TraceContext struct {
	TraceID      string `json:"trace_id,omitempty"`
	SpanID       string `json:"span_id,omitempty"`
	ParentSpanID string `json:"parent_span_id,omitempty"`
	Sampled      bool   `json:"sampled"`
}

// IsZero melaporkan tidak ada trace context aktif.
func (tc TraceContext) IsZero() bool { return tc == TraceContext{} }

// Validate memeriksa trace context utuh: nol valid, sebagian terisi tidak.
func (tc TraceContext) Validate() error {
	if tc.IsZero() {
		return nil
	}
	if err := validateHexField(tc.TraceID, 32, "trace ID"); err != nil {
		return err
	}
	if err := validateHexField(tc.SpanID, 16, "span ID"); err != nil {
		return err
	}
	if tc.ParentSpanID != "" {
		if err := validateHexField(tc.ParentSpanID, 16, "parent span ID"); err != nil {
			return err
		}
	}
	return nil
}

func validateHexField(value string, length int, field string) error {
	if len(value) != length || !isLowerHex(value) || isAllZeroHex(value) {
		return fmt.Errorf("%w: %s must be %d lowercase hex characters and not all zero", errs.ErrInvalidArgument, field, length)
	}
	return nil
}

func isLowerHex(s string) bool {
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !(c >= '0' && c <= '9' || c >= 'a' && c <= 'f') {
			return false
		}
	}
	return len(s) > 0
}

func isAllZeroHex(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] != '0' {
			return false
		}
	}
	return len(s) > 0
}

func randomHex(bytesLen int) (string, error) {
	for {
		buf := make([]byte, bytesLen)
		if _, err := rand.Read(buf); err != nil {
			return "", fmt.Errorf("generate trace identifier: %w", err)
		}
		id := hex.EncodeToString(buf)
		if !isAllZeroHex(id) {
			return id, nil
		}
	}
}

// NewTraceContext membuat trace context akar baru dengan span acak.
// Pembuat keputusan sampling ada pada pemanggil; paket ini tidak
// mengaktifkan pengiriman ke mana pun.
func NewTraceContext(sampled bool) (TraceContext, error) {
	traceID, err := randomHex(16)
	if err != nil {
		return TraceContext{}, err
	}
	spanID, err := randomHex(8)
	if err != nil {
		return TraceContext{}, err
	}
	return TraceContext{TraceID: traceID, SpanID: spanID, Sampled: sampled}, nil
}

// Child membuat span anak: trace ID dan keputusan sampled diwarisi,
// ParentSpanID menjadi span saat ini, dan SpanID diganti acak baru.
func (tc TraceContext) Child() (TraceContext, error) {
	if err := tc.Validate(); err != nil {
		return TraceContext{}, err
	}
	if tc.IsZero() {
		return TraceContext{}, fmt.Errorf("%w: cannot create child span from empty trace context", errs.ErrInvalidArgument)
	}
	spanID, err := randomHex(8)
	if err != nil {
		return TraceContext{}, err
	}
	return TraceContext{TraceID: tc.TraceID, SpanID: spanID, ParentSpanID: tc.SpanID, Sampled: tc.Sampled}, nil
}

// String memformat trace context sebagai header W3C traceparent versi 00.
// Trace context kosong atau tidak valid menghasilkan string kosong.
func (tc TraceContext) String() string {
	if tc.Validate() != nil || tc.IsZero() {
		return ""
	}
	flags := "00"
	if tc.Sampled {
		flags = "01"
	}
	return "00-" + tc.TraceID + "-" + tc.SpanID + "-" + flags
}

// ParseTraceparent mengurai header W3C traceparent versi 00 secara ketat:
// versi lain, huruf besar, panjang salah, nilai semua-nol, dan flag non-hex
// ditolak. Header tracestate tidak diparsing atau diteruskan oleh T21.0.
func ParseTraceparent(s string) (TraceContext, error) {
	parts := strings.Split(s, "-")
	if len(parts) != 4 || parts[0] != "00" {
		return TraceContext{}, fmt.Errorf("%w: traceparent must use version 00", errs.ErrInvalidArgument)
	}
	flags, err := parseFlags(parts[3])
	if err != nil {
		return TraceContext{}, err
	}
	tc := TraceContext{TraceID: parts[1], SpanID: parts[2], Sampled: flags&0x01 == 0x01}
	if err := tc.Validate(); err != nil {
		return TraceContext{}, err
	}
	return tc, nil
}

func parseFlags(s string) (byte, error) {
	if len(s) != 2 || !isLowerHex(s) {
		return 0, fmt.Errorf("%w: traceparent flags must be two lowercase hex characters", errs.ErrInvalidArgument)
	}
	b, err := hex.DecodeString(s)
	if err != nil {
		return 0, fmt.Errorf("%w: traceparent flags must be two lowercase hex characters", errs.ErrInvalidArgument)
	}
	return b[0], nil
}

type correlationKey struct{}
type traceContextKey struct{}

// WithCorrelation menyimpan korelasi tervalidasi ke konteks. Korelasi
// kosong valid dan berarti stage berjalan tanpa korelasi.
func WithCorrelation(ctx context.Context, c Correlation) (context.Context, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := c.Validate(); err != nil {
		return nil, err
	}
	return context.WithValue(ctx, correlationKey{}, c), nil
}

// CorrelationFromContext mengembalikan korelasi dari konteks, atau korelasi
// kosong bila tidak ada.
func CorrelationFromContext(ctx context.Context) Correlation {
	if ctx == nil {
		return Correlation{}
	}
	c, _ := ctx.Value(correlationKey{}).(Correlation)
	return c
}

// WithTraceContext menyimpan trace context tervalidasi ke konteks.
func WithTraceContext(ctx context.Context, tc TraceContext) (context.Context, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := tc.Validate(); err != nil {
		return nil, err
	}
	return context.WithValue(ctx, traceContextKey{}, tc), nil
}

// TraceContextFromContext mengembalikan trace context dari konteks, atau
// trace context kosong bila tidak ada.
func TraceContextFromContext(ctx context.Context) TraceContext {
	if ctx == nil {
		return TraceContext{}
	}
	tc, _ := ctx.Value(traceContextKey{}).(TraceContext)
	return tc
}
