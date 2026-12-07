package serving

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Inferencer adalah kontrak minimal runtime inferensi untuk layer server.
type Inferencer interface {
	Infer(ctx context.Context, input any) (any, error)
}

// BackendInfo adalah diagnostik backend yang dilaporkan API. Nilai diisi oleh
// layer komposisi; server tidak menyimpulkan akselerasi hardware sendiri.
type BackendInfo struct {
	Name                string `json:"name"`
	Kind                int    `json:"kind"`
	Class               string `json:"class"`
	HardwareAccelerated bool   `json:"hardware_accelerated"`
}

// ModelInfo adalah metadata model yang diekspos API.
type ModelInfo struct {
	ModelID  string       `json:"model_id"`
	Version  string       `json:"version"`
	Revision string       `json:"revision,omitempty"`
	Ready    bool         `json:"ready"`
	Backend  *BackendInfo `json:"backend,omitempty"`
}

// Config mengatur server API.
type Config struct {
	MaxBodyBytes     int64
	MaxResponseBytes int64
	RequestTimeout   time.Duration
	Auth             func(*http.Request) error
	RateLimit        func(*http.Request) error
	// Logger mencatat satu event terstruktur per request. Nil berarti logging
	// dinonaktifkan.
	Logger *slog.Logger
}

func (c Config) withDefaults() Config {
	if c.MaxBodyBytes <= 0 {
		c.MaxBodyBytes = 1 << 20
	}
	if c.MaxResponseBytes <= 0 {
		c.MaxResponseBytes = 4 << 20
	}
	if c.RequestTimeout <= 0 {
		c.RequestTimeout = 30 * time.Second
	}
	return c
}

// Server adalah layer HTTP opsional untuk inferensi.
type Server struct {
	cfg      Config
	mu       sync.RWMutex
	models   []ModelInfo
	infer    Inferencer
	stream   StreamInferencer
	mux      *http.ServeMux
	ready    atomic.Bool
	reqCount atomic.Int64
}

// New membuat server baru dengan satu model default.
func New(cfg Config, model ModelInfo, infer Inferencer) (*Server, error) {
	if infer == nil {
		return nil, errors.New("serving: inferencer is required")
	}
	if err := validateModel(model); err != nil {
		return nil, err
	}
	s := &Server{cfg: cfg.withDefaults(), models: []ModelInfo{model}, infer: infer}
	s.stream, _ = infer.(StreamInferencer)
	s.ready.Store(model.Ready)
	s.mux = s.routes()
	return s, nil
}

func validateModel(model ModelInfo) error {
	if model.ModelID == "" || model.Version == "" {
		return errors.New("serving: model_id and version are required")
	}
	return nil
}

// SetReady mengubah status readiness global untuk semua model.
func (s *Server) SetReady(v bool) { s.ready.Store(v) }

// SetModels mengganti daftar model yang diekspos. Model pertama menjadi default
// untuk endpoint metadata tanpa model_id.
func (s *Server) SetModels(models []ModelInfo) error {
	if len(models) == 0 {
		return errors.New("serving: at least one model is required")
	}
	seen := make(map[string]struct{}, len(models))
	for _, model := range models {
		if err := validateModel(model); err != nil {
			return err
		}
		if _, ok := seen[model.ModelID]; ok {
			return fmt.Errorf("serving: duplicate model_id %q", model.ModelID)
		}
		seen[model.ModelID] = struct{}{}
	}
	s.mu.Lock()
	s.models = append([]ModelInfo(nil), models...)
	s.mu.Unlock()
	return nil
}

// Models mengembalikan salinan metadata model dengan status readiness saat ini.
func (s *Server) Models() []ModelInfo {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]ModelInfo, len(s.models))
	ready := s.ready.Load()
	for i, model := range s.models {
		model.Ready = ready
		out[i] = model
	}
	return out
}

func (s *Server) modelByID(id string) (ModelInfo, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	for _, model := range s.models {
		if model.ModelID == id {
			model.Ready = s.ready.Load()
			return model, true
		}
	}
	return ModelInfo{}, false
}

func (s *Server) defaultModel() (ModelInfo, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if len(s.models) == 0 {
		return ModelInfo{}, false
	}
	model := s.models[0]
	model.Ready = s.ready.Load()
	return model, true
}

// Handler mengembalikan http.Handler dengan endpoint versi /v1.
func (s *Server) Handler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		reqID := sanitizeRequestID(r.Header.Get("X-Request-ID"))
		if reqID == "" {
			reqID = fmt.Sprintf("req-%d-%d", time.Now().UnixNano(), s.reqCount.Add(1))
		}
		w.Header().Set("X-Request-ID", reqID)
		rec := &statusRecorder{ResponseWriter: w}
		start := time.Now()
		s.serve(rec, r, reqID)
		s.logRequest(r, reqID, rec, start)
	})
}

// serve menjalankan auth/rate limit hanya untuk jalur API /v1. Health dan
// readiness tetap publik agar probe tidak membutuhkan kredensial atau kuota.
func (s *Server) serve(w http.ResponseWriter, r *http.Request, reqID string) {
	if strings.HasPrefix(r.URL.Path, "/v1/") {
		if s.cfg.Auth != nil {
			if err := s.cfg.Auth(r); err != nil {
				// Error auth milik integrator tidak dipantulkan mentah ke klien:
				// pesannya dapat memuat URL upstream, path, atau detail kredensial.
				writeJSON(w, http.StatusUnauthorized, map[string]any{"error": "unauthorized", "request_id": reqID})
				return
			}
		}
		if s.cfg.RateLimit != nil {
			if err := s.cfg.RateLimit(r); err != nil {
				writeJSON(w, http.StatusTooManyRequests, map[string]any{"error": "too many requests", "request_id": reqID})
				return
			}
		}
	}
	s.mux.ServeHTTP(w, r)
}

func (s *Server) routes() *http.ServeMux {
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", s.handleHealth)
	mux.HandleFunc("/readyz", s.handleReady)
	mux.HandleFunc("/v1/models", s.handleModels)
	mux.HandleFunc("/v1/models/{model_id}", s.handleModelByID)
	mux.HandleFunc("/v1/model", s.handleModel)
	mux.HandleFunc("/v1/infer", s.handleInfer)
	mux.HandleFunc("/v1/infer/stream", s.handleInferStream)
	return mux
}

func (s *Server) logRequest(r *http.Request, reqID string, rec *statusRecorder, start time.Time) {
	if s.cfg.Logger == nil {
		return
	}
	status := rec.status
	if status == 0 {
		status = http.StatusOK
	}
	s.cfg.Logger.Info("http_request",
		"request_id", reqID,
		"method", r.Method,
		"path", r.URL.Path,
		"status", status,
		"bytes", rec.bytes,
		"duration_ms", time.Since(start).Milliseconds(),
	)
}

func (s *Server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"status": "ok"})
}

func (s *Server) handleReady(w http.ResponseWriter, _ *http.Request) {
	if !s.ready.Load() {
		writeJSON(w, http.StatusServiceUnavailable, map[string]any{"status": "not_ready"})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"status": "ready"})
}

type modelListResponse struct {
	Models []ModelInfo `json:"models"`
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	reqID := requestID(w)
	if !requireMethod(w, r, http.MethodGet, reqID) {
		return
	}
	writeJSONLimited(w, http.StatusOK, modelListResponse{Models: s.Models()}, s.cfg.MaxResponseBytes)
}

func (s *Server) handleModel(w http.ResponseWriter, r *http.Request) {
	reqID := requestID(w)
	if !requireMethod(w, r, http.MethodGet, reqID) {
		return
	}
	if id := strings.TrimSpace(r.URL.Query().Get("model_id")); id != "" {
		model, ok := s.modelByID(id)
		if !ok {
			writeJSON(w, http.StatusNotFound, map[string]any{"error": "model not found", "request_id": reqID})
			return
		}
		writeJSONLimited(w, http.StatusOK, model, s.cfg.MaxResponseBytes)
		return
	}
	model, ok := s.defaultModel()
	if !ok {
		writeJSON(w, http.StatusNotFound, map[string]any{"error": "no model configured", "request_id": reqID})
		return
	}
	writeJSONLimited(w, http.StatusOK, model, s.cfg.MaxResponseBytes)
}

func (s *Server) handleModelByID(w http.ResponseWriter, r *http.Request) {
	reqID := requestID(w)
	if !requireMethod(w, r, http.MethodGet, reqID) {
		return
	}
	model, ok := s.modelByID(r.PathValue("model_id"))
	if !ok {
		writeJSON(w, http.StatusNotFound, map[string]any{"error": "model not found", "request_id": reqID})
		return
	}
	writeJSONLimited(w, http.StatusOK, model, s.cfg.MaxResponseBytes)
}

type inferRequest struct {
	Input any `json:"input"`
}
type inferResponse struct {
	RequestID string `json:"request_id"`
	Output    any    `json:"output"`
}

func decodeInferRequest(w http.ResponseWriter, r *http.Request, maxBytes int64) (inferRequest, error) {
	var req inferRequest
	r.Body = http.MaxBytesReader(w, r.Body, maxBytes)
	defer r.Body.Close()
	dec := json.NewDecoder(r.Body)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&req); err != nil {
		return req, err
	}
	if err := dec.Decode(&struct{}{}); err != io.EOF {
		if err == nil {
			return req, errors.New("multiple JSON values")
		}
		return req, err
	}
	return req, nil
}

func decodeErrorStatus(err error) int {
	var maxErr *http.MaxBytesError
	if errors.As(err, &maxErr) {
		return http.StatusRequestEntityTooLarge
	}
	return http.StatusBadRequest
}

func (s *Server) handleInfer(w http.ResponseWriter, r *http.Request) {
	reqID := requestID(w)
	if !requireMethod(w, r, http.MethodPost, reqID) {
		return
	}
	if !s.ready.Load() {
		writeJSON(w, http.StatusServiceUnavailable, map[string]any{"error": "model not ready", "request_id": reqID})
		return
	}
	req, err := decodeInferRequest(w, r, s.cfg.MaxBodyBytes)
	if err != nil {
		writeJSON(w, decodeErrorStatus(err), map[string]any{"error": "invalid request: " + err.Error(), "request_id": reqID})
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), s.cfg.RequestTimeout)
	defer cancel()
	out, err := s.infer.Infer(ctx, req.Input)
	if err != nil {
		status := http.StatusBadGateway
		message := "inference failed"
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			status = http.StatusRequestTimeout
			message = "request timeout"
		}
		// Detail error inferencer (path internal, URL upstream) tidak
		// dipantulkan mentah ke klien jaringan.
		writeJSON(w, status, map[string]any{"error": message, "request_id": reqID})
		return
	}
	writeJSONLimited(w, http.StatusOK, inferResponse{RequestID: reqID, Output: out}, s.cfg.MaxResponseBytes)
}

func requireMethod(w http.ResponseWriter, r *http.Request, method, reqID string) bool {
	if r.Method == method {
		return true
	}
	w.Header().Set("Allow", method)
	writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed", "request_id": reqID})
	return false
}

func requestID(w http.ResponseWriter) string { return w.Header().Get("X-Request-ID") }

// sanitizeRequestID menerima hanya ID ASCII yang terlihat dan berukuran wajar,
// sehingga nilai dari klien tidak dapat menyuntikkan baris log baru.
func sanitizeRequestID(id string) string {
	id = strings.TrimSpace(id)
	if id == "" || len(id) > 128 {
		return ""
	}
	for _, r := range id {
		if r < 0x21 || r > 0x7e {
			return ""
		}
	}
	return id
}

type statusRecorder struct {
	http.ResponseWriter
	status int
	bytes  int
}

func (r *statusRecorder) WriteHeader(code int) {
	if r.status == 0 {
		r.status = code
		r.ResponseWriter.WriteHeader(code)
	}
}

func (r *statusRecorder) Write(p []byte) (int, error) {
	if r.status == 0 {
		r.status = http.StatusOK
	}
	n, err := r.ResponseWriter.Write(p)
	r.bytes += n
	return n, err
}

func (r *statusRecorder) Unwrap() http.ResponseWriter { return r.ResponseWriter }

func (r *statusRecorder) Flush() {
	if f, ok := r.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeJSONLimited(w http.ResponseWriter, status int, v any, limit int64) {
	var buf bytes.Buffer
	if err := json.NewEncoder(&buf).Encode(v); err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]any{"error": "encode response"})
		return
	}
	if limit > 0 && int64(buf.Len()) > limit {
		writeJSON(w, http.StatusInternalServerError, map[string]any{"error": "response too large"})
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(buf.Bytes())
}
