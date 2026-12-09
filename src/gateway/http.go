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

// resolveSpanCategory memetakan kode kegagalan resolusi ke kategori
// taksonomi observability tertutup.
func resolveSpanCategory(eo *errorObject) observability.ErrorCategory {
	if eo == nil {
		return observability.ErrorCategoryNone
	}
	switch eo.Code {
	case "model_not_found":
		return observability.ErrorCategoryNotFound
	case "model_not_capable":
		return observability.ErrorCategoryUnsupported
	default:
		return observability.ErrorCategoryInvalidArgument
	}
}

// resolveSpanError memetakan kegagalan resolusi model ke error pembawa
// kategori span. Error ini hanya dipakai untuk klasifikasi span dan
// tidak pernah ditulis ke respons klien.
func resolveSpanError(eo *errorObject) error {
	if eo == nil {
		return nil
	}
	if eo.Code == "model_not_found" {
		return fmt.Errorf("%w: model not found", errs.ErrNodeNotFound)
	}
	return fmt.Errorf("%w: model resolution failed", errs.ErrInvalidArgument)
}

func writeResolveError(w http.ResponseWriter, r *http.Request, eo *errorObject) {
	status := http.StatusBadRequest
	if eo.Code == "model_not_found" {
		status = http.StatusNotFound
	}
	eo.RequestID = requestID(r)
	writeJSON(w, status, errorEnvelope{Error: *eo})
}

func (s *Server) handleHealthz(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet) {
		return
	}
	// Liveness publik minimal: status ok selama proses menjawab,
	// ditambah state ringkas (healthy/degraded/draining/not_ready)
	// tanpa hitungan, alasan, atau detail internal.
	pub := s.healthSnapshot().Public()
	if pub.Status == "dead" {
		writeJSON(w, http.StatusServiceUnavailable, map[string]any{"status": "dead", "state": "dead", "ready": false})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"status": "ok", "state": pub.Status, "ready": pub.Ready})
}

func (s *Server) handleReadyz(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet) {
		return
	}
	if !s.requireScope(w, r, ScopeDiagnosticsRead, "diagnostics.read") {
		return
	}
	snap := s.healthSnapshot()
	body := map[string]any{
		"status":   "not_ready",
		"state":    string(snap.State),
		"ready":    snap.Ready(),
		"degraded": snap.Degraded,
		"draining": snap.Draining,
		"models":   len(s.models),
	}
	if snap.Ready() {
		body["status"] = "ready"
		writeJSON(w, http.StatusOK, body)
		return
	}
	writeJSON(w, http.StatusServiceUnavailable, body)
}

type limitsJSON struct {
	MaxBodyBytes       int64 `json:"max_body_bytes"`
	MaxPromptBytes     int   `json:"max_prompt_bytes"`
	MaxMessages        int   `json:"max_messages"`
	MaxTokensCap       int   `json:"max_tokens_cap"`
	DefaultMaxTokens   int   `json:"default_max_tokens"`
	MaxEmbedInputs     int   `json:"max_embed_inputs"`
	MaxEmbedInputBytes int   `json:"max_embed_input_bytes"`
	MaxResponseBytes   int64 `json:"max_response_bytes"`
}

func (s *Server) handleDiagnostics(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet) {
		return
	}
	if !s.requireScope(w, r, ScopeDiagnosticsRead, "diagnostics.read") {
		return
	}
	healthSnap := s.healthSnapshot()
	payload := map[string]any{
		"status": "ok",
		"health": healthSnap,
		"models": append([]string(nil), s.order...),
		"limits": limitsJSON{
			MaxBodyBytes:       s.cfg.MaxBodyBytes,
			MaxPromptBytes:     s.cfg.MaxPromptBytes,
			MaxMessages:        s.cfg.MaxMessages,
			MaxTokensCap:       s.cfg.MaxTokensCap,
			DefaultMaxTokens:   s.cfg.DefaultMaxTokens,
			MaxEmbedInputs:     s.cfg.MaxEmbedInputs,
			MaxEmbedInputBytes: s.cfg.MaxEmbedInputBytes,
			MaxResponseBytes:   s.cfg.MaxResponseBytes,
		},
		"requests": s.Stats(),
	}
	if len(s.cfg.SLODefinitions) > 0 {
		inputs := observability.SLOInputs{Health: &healthSnap}
		if memProfile, err := observability.CollectMemoryProfile(observability.MemoryInputs{}); err == nil {
			inputs.Memory = &memProfile
		}
		evals := observability.EvaluateSLOs(s.cfg.SLODefinitions, inputs)
		payload["slos"] = evals
		if s.sloEvaluator != nil {
			if signals, err := s.sloEvaluator.Evaluate(s.cfg.AlertRules, s.cfg.SLODefinitions, evals); err == nil {
				payload["alerts"] = signals
			}
		}
	}
	if router := s.router.Load(); router != nil {
		payload["router"] = router.Metrics()
		if batchViews := router.BatcherStats(); len(batchViews) > 0 {
			payload["embed_batchers"] = batchViews
		}
		if dir := router.cfg.Directory; dir != nil {
			views := dir.List()
			truncated := len(views) > 1000
			if truncated {
				views = views[:1000]
			}
			workers := make([]map[string]any, 0, len(views))
			for _, view := range views {
				workers = append(workers, map[string]any{
					"worker_id":      view.Descriptor.WorkerID,
					"model_id":       view.Descriptor.ModelID,
					"revision":       view.Descriptor.ModelRevision,
					"state":          view.State,
					"expired":        view.Expired,
					"platform":       view.Descriptor.Platform,
					"memory_bytes":   view.Descriptor.MemoryBytes,
					"max_concurrent": view.Descriptor.MaxConcurrent,
				})
			}
			payload["workers"] = workers
			payload["workers_truncated"] = truncated
		}
	}
	writeJSON(w, http.StatusOK, payload)
}
