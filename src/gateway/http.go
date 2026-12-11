package gateway

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/observability"
)

type requestIDKey struct{}

// requestID mengambil ID request dari context (diisi middleware).
func requestID(r *http.Request) string {
	if id, ok := r.Context().Value(requestIDKey{}).(string); ok {
		return id
	}
	return ""
}

// withRequestID menetapkan X-Request-Id: dari klien bila valid (≤128 byte
// printable tanpa spasi/control), selain itu dibuat urut per server.
// Konteks request juga membawa observability.Correlation (request ID
// selalu, correlation ID dan traceparent bila header masuk valid);
// header propagasi yang rusak hanya menjatuhkan telemetry, tidak pernah
// menggagalkan request. Tenant/worker tidak pernah diambil dari header.
func (s *Server) withRequestID(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		id := r.Header.Get("X-Request-Id")
		if !validRequestID(id) {
			id = fmt.Sprintf("req-%d", s.nextReqID.Add(1))
		}
		w.Header().Set("X-Request-Id", id)
		ctx := context.WithValue(r.Context(), requestIDKey{}, id)
		if corrCtx, err := observability.WithCorrelation(ctx, observability.Correlation{RequestID: id}); err == nil {
			ctx = corrCtx
		}
		if corr, tc, err := observability.ExtractPropagationHeaders(r.Header); err == nil {
			corr.RequestID = id
			if corrCtx, err := observability.WithCorrelation(ctx, corr); err == nil {
				ctx = corrCtx
			}
			if !tc.IsZero() {
				if traceCtx, err := observability.WithTraceContext(ctx, tc); err == nil {
					ctx = traceCtx
				}
			}
		}
		// Dengan tracer terpasang dan tanpa traceparent masuk, buat akar
		// trace ingress sekali di sini: span resolve/route/rpc pada
		// request yang sama menjadi anak dari akar yang sama, bukan
		// trace yatim yang terpisah per span.
		if s.cfg.Tracer != nil && observability.TraceContextFromContext(ctx).IsZero() {
			if root, err := observability.NewTraceContext(false); err == nil {
				if traceCtx, err := observability.WithTraceContext(ctx, root); err == nil {
					ctx = traceCtx
				}
			}
		}
		next.ServeHTTP(w, r.WithContext(ctx))
	})
}

func validRequestID(id string) bool {
	if id == "" || len(id) > 128 {
		return false
	}
	for i := 0; i < len(id); i++ {
		c := id[i]
		if c <= ' ' || c == 0x7f {
			return false
		}
	}
	return true
}

type identityKey struct{}

// identityFrom mengambil identitas terautentikasi dari context request;
// ok=false berarti mode lokal tanpa autentikasi terkonfigurasi.
func identityFrom(r *http.Request) (ClientIdentity, bool) {
	id, ok := r.Context().Value(identityKey{}).(ClientIdentity)
	return id, ok
}

func bearerToken(r *http.Request) string {
	header := r.Header.Get("Authorization")
	token, ok := strings.CutPrefix(header, "Bearer ")
	if !ok {
		return ""
	}
	return strings.TrimSpace(token)
}

// withIdentity mengautentikasi request bila ClientAuth (atau token
// legacy AuthToken) dikonfigurasi, dan menyimpan identitas di context
// untuk pemeriksaan scope/kuota handler. Tanpa konfigurasi, request
// diteruskan tanpa identitas (mode lokal in-process).
func (s *Server) withIdentity(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if s.cfg.ClientAuth != nil {
			id, err := s.cfg.ClientAuth.Authenticate(r.Context(), bearerToken(r))
			if err != nil {
				s.auditEvent(r, "auth.failed", "", "denied")
				w.Header().Set("WWW-Authenticate", "Bearer")
				writeError(w, r, http.StatusUnauthorized, "authentication_error", "unauthorized", "missing or invalid credentials")
				return
			}
			next(w, r.WithContext(withClientIdentity(r.Context(), id)))
			return
		}
		if s.cfg.AuthToken != "" {
			got := bearerToken(r)
			if subtle.ConstantTimeCompare([]byte(got), []byte(s.cfg.AuthToken)) != 1 {
				s.auditEvent(r, "auth.failed", "", "denied")
				w.Header().Set("WWW-Authenticate", "Bearer")
				writeError(w, r, http.StatusUnauthorized, "authentication_error", "unauthorized", "missing or invalid credentials")
				return
			}
			id := ClientIdentity{KeyID: "legacy-token", Scopes: AllScopes()}
			next(w, r.WithContext(withClientIdentity(r.Context(), id)))
			return
		}
		next(w, r)
	}
}

// auditEvent mengirim satu AuditEvent aman-payload ke sink terkonfigurasi.
func (s *Server) auditEvent(r *http.Request, action, modelID, outcome string) {
	if s.cfg.AuditSink == nil {
		return
	}
	id, _ := identityFrom(r)
	s.cfg.AuditSink(AuditEvent{
		Time: s.now(), RequestID: requestID(r),
		TenantID: id.TenantID, KeyID: id.KeyID,
		Action: action, ModelID: modelID, Outcome: outcome,
	})
}

// requireScope menegakkan scope endpoint untuk identitas terautentikasi.
// Mode tanpa identitas (lokal) selalu lolos. Penolakan diaudit.
func (s *Server) requireScope(w http.ResponseWriter, r *http.Request, scope Scope, action string) bool {
	id, authenticated := identityFrom(r)
	if !authenticated || id.HasScope(scope) {
		return true
	}
	s.auditEvent(r, action, "", "denied")
	writeError(w, r, http.StatusForbidden, "permission_error", "insufficient_scope", "insufficient scope for this operation")
	return false
}

// tenantModelAllowed memeriksa ACL tenant→model. Tanpa peta ACL atau
// tanpa identitas tenant, semua model boleh (mode lokal/legacy).
func (s *Server) tenantModelAllowed(id ClientIdentity, modelID string) bool {
	if len(s.cfg.TenantModels) == 0 || id.TenantID == "" {
		return true
	}
	allowed, ok := s.cfg.TenantModels[id.TenantID]
	if !ok {
		return false
	}
	for _, m := range allowed {
		if m == modelID {
			return true
		}
	}
	return false
}

// acquireTenant mengambil slot kuota tenant terautentikasi. Mengembalikan
// release yang wajib dipanggil (defer) pemanggil pada jalur sukses.
// Penolakan menulis respons 429 dengan header Retry-After.
func (s *Server) acquireTenant(w http.ResponseWriter, r *http.Request, action, modelID string) (func(), bool) {
	if s.limiter == nil {
		return func() {}, true
	}
	id, authenticated := identityFrom(r)
	if !authenticated {
		return func() {}, true
	}
	release, retryAfter, ok := s.limiter.Acquire(id.quotaKey())
	if !ok {
		secs := int(retryAfter.Seconds())
		if secs < 1 {
			secs = 1
		}
		w.Header().Set("Retry-After", fmt.Sprint(secs))
		s.auditEvent(r, action, modelID, "denied")
		writeError(w, r, http.StatusTooManyRequests, "rate_limit_error", "rate_limited", "tenant request limit exceeded")
		return nil, false
	}
	return release, true
}

// --- respons error terstruktur ---

type errorObject struct {
	Message   string `json:"message"`
	Type      string `json:"type"`
	Code      string `json:"code"`
	RequestID string `json:"request_id,omitempty"`
}

type errorEnvelope struct {
	Error errorObject `json:"error"`
}

// Pesan error selalu statis/generik: tidak pernah meneruskan teks backend
// atau isi request (prompt/dokumen/rahasia) ke klien maupun log.
func writeError(w http.ResponseWriter, r *http.Request, status int, errType, code, message string) {
	writeJSON(w, status, errorEnvelope{Error: errorObject{
		Message: message, Type: errType, Code: code, RequestID: requestID(r),
	}})
}

func writeJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(value)
}

func requireMethod(w http.ResponseWriter, r *http.Request, method string) bool {
	if r.Method != method {
		w.Header().Set("Allow", method)
		writeError(w, r, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "method not allowed")
		return false
	}
	return true
}

// mapBackendError memetakan error backend ke respons error generik.
func mapBackendError(w http.ResponseWriter, r *http.Request, err error) {
	switch {
	case errors.Is(err, memory.ErrMemoryLimit):
		writeError(w, r, http.StatusTooManyRequests, "rate_limit_error", "limit_exceeded", "request exceeds configured limit")
	case errors.Is(err, ErrWorkerUnavailable):
		writeError(w, r, http.StatusBadGateway, "upstream_error", "worker_unavailable", "worker unavailable")
	case errors.Is(err, ErrNoEligibleWorker):
		writeError(w, r, http.StatusServiceUnavailable, "service_unavailable", "no_eligible_worker", "no eligible worker for this request")
	case errors.Is(err, ErrRouterStopped):
		writeError(w, r, http.StatusServiceUnavailable, "service_unavailable", "router_stopped", "service is shutting down")
	case errors.Is(err, ErrDuplicateRequest):
		writeError(w, r, http.StatusConflict, "invalid_request_error", "duplicate_request", "duplicate idempotent stream request")
	case errors.Is(err, errs.ErrResourceExhausted):
		writeError(w, r, http.StatusTooManyRequests, "rate_limit_error", "limit_exceeded", "request exceeds configured limit")
	case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
		writeError(w, r, 499, "invalid_request_error", "request_cancelled", "request cancelled")
	case errors.Is(err, errs.ErrInvalidArgument):
		writeError(w, r, http.StatusBadRequest, "invalid_request_error", "invalid_request", "invalid request")
	case errors.Is(err, errs.ErrUnsupportedOperation), errors.Is(err, errs.ErrUnsupportedArchitecture):
		writeError(w, r, http.StatusBadRequest, "invalid_request_error", "unsupported_operation", "operation not supported by this backend")
	default:
		writeError(w, r, http.StatusInternalServerError, "internal_error", "internal_error", "internal error")
	}
}

func decoderFor(data []byte) *json.Decoder {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	return dec
}

// decodeJSON membaca body terbatas dan men-decode ketat (field tak dikenal
// dan data sisa setelah JSON ditolak). Kegagalan menulis respons error.
func (s *Server) decodeJSON(w http.ResponseWriter, r *http.Request, dst any) bool {
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, s.cfg.MaxBodyBytes))
	if err != nil {
		var maxErr *http.MaxBytesError
		if errors.As(err, &maxErr) {
			writeError(w, r, http.StatusRequestEntityTooLarge, "invalid_request_error", "request_too_large", "request body too large")
		} else {
			writeError(w, r, http.StatusBadRequest, "invalid_request_error", "invalid_json", "invalid JSON request")
		}
		return false
	}
	dec := json.NewDecoder(bytes.NewReader(body))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		writeError(w, r, http.StatusBadRequest, "invalid_request_error", "invalid_json", "invalid JSON request")
		return false
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		writeError(w, r, http.StatusBadRequest, "invalid_request_error", "invalid_json", "invalid JSON request")
		return false
	}
	return true
}

// requestContext menerapkan MaxRequestDuration bila dikonfigurasi.
func (s *Server) requestContext(r *http.Request) (context.Context, context.CancelFunc) {
	if s.cfg.MaxRequestDuration > 0 {
		return context.WithTimeout(r.Context(), s.cfg.MaxRequestDuration)
	}
	return context.WithCancel(r.Context())
}

// track mencatat awal request inference dan mengembalikan penyelesaian.
func (s *Server) track() func(ok bool) {
	s.started.Add(1)
	s.active.Add(1)
	return func(ok bool) {
		s.active.Add(-1)
		if ok {
			s.completed.Add(1)
		} else {
			s.failed.Add(1)
		}
	}
}

// resolveModel memilih model untuk request. id kosong hanya dapat
// dipenuhi bila tepat satu model terdaftar yang memiliki kapabilitas itu.
func (s *Server) resolveModel(ctx context.Context, id string, chat bool) (result Model, eo *errorObject) {
	if s.cfg.Tracer != nil {
		var span *observability.Span
		_, span = s.cfg.Tracer.Start(ctx, observability.StageModelResolve)
		defer func() {
			span.EndWithCategory(resolveSpanError(eo), resolveSpanCategory(eo))
		}()
	}
	want := func(m Model) bool {
		if chat {
			return m.Chat != nil
		}
		return m.Embed != nil
	}
	if id == "" {
		var matches []Model
		for _, mid := range s.order {
			if m := s.models[mid]; want(m) {
				matches = append(matches, m)
			}
		}
		if len(matches) == 1 {
			return matches[0], nil
		}
		eo := &errorObject{Message: "model is required", Type: "invalid_request_error", Code: "model_required"}
		return Model{}, eo
	}
	m, ok := s.models[id]
	if !ok {
		eo := &errorObject{Message: "model not found", Type: "invalid_request_error", Code: "model_not_found"}
		return Model{}, eo
	}
	if !want(m) {
		code := "model_not_capable"
		eo := &errorObject{Message: "model does not support this operation", Type: "invalid_request_error", Code: code}
		return Model{}, eo
	}
	return m, nil
}
