package gateway

import (
	"bufio"
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/observability"
)

// ErrWorkerUnavailable berarti executor worker tidak dapat dijangkau
// atau menjawab dengan status tak valid (node loss, partition, respons
// korup). Retry/failover router memperlakukannya sebagai kegagalan
// worker yang dapat diganti kandidat lain sesuai kebijakan retry.
var ErrWorkerUnavailable = errors.New("gotorch: gateway worker unavailable")

const maxWorkerResponseBytes = 4 << 20

// HTTPWorkerExecutor adalah WorkerExecutor yang berbicara ke proses
// worker lewat HTTP JSON/SSE sederhana:
//
//	POST /worker/chat         {prompt,max_tokens,session_id} -> {text,usage}
//	POST /worker/chat/stream  {prompt,max_tokens,session_id} -> SSE data {delta} ... {done,usage}
//	POST /worker/embed        {inputs} -> {vectors}
//
// Token bearer dikirim bila Token diisi; transport (TLS/mTLS) adalah
// milik http.Client yang diberikan pemanggil (lihat ClientTLSConfig).
// Cancellation context pemanggil membatalkan request HTTP yang berjalan.
type HTTPWorkerExecutor struct {
	BaseURL string
	Token   string
	Client  *http.Client
	// Tracer, bila diisi, merekam span worker.rpc per panggilan dan
	// konteks trace span itu diteruskan sebagai header traceparent.
	// Nil berarti tanpa span client, tetapi trace context yang sudah
	// ada di konteks pemanggil tetap diteruskan apa adanya.
	Tracer *observability.Tracer
}

// NewHTTPWorkerExecutor membuat executor dengan validasi BaseURL.
func NewHTTPWorkerExecutor(baseURL, token string, client *http.Client) (*HTTPWorkerExecutor, error) {
	parsed, err := url.Parse(baseURL)
	if err != nil || parsed.Host == "" || (parsed.Scheme != "http" && parsed.Scheme != "https") {
		return nil, fmt.Errorf("%w: invalid worker base URL %q", errs.ErrInvalidArgument, baseURL)
	}
	if client == nil {
		client = &http.Client{}
	}
	return &HTTPWorkerExecutor{BaseURL: strings.TrimRight(baseURL, "/"), Token: token, Client: client}, nil
}

func (e *HTTPWorkerExecutor) client() *http.Client {
	if e.Client != nil {
		return e.Client
	}
	return &http.Client{}
}

type workerChatRequest struct {
	Prompt    string `json:"prompt"`
	MaxTokens int    `json:"max_tokens"`
	SessionID string `json:"session_id,omitempty"`
}

type workerEmbedRequest struct {
	Inputs []string `json:"inputs"`
}

// injectPropagationHeaders meneruskan correlation ID, request ID, dan
// traceparent dari konteks ke request worker. Nilai konteks hanya dapat
// berasal dari WithCorrelation/WithTraceContext yang tervalidasi, jadi
// kegagalan di sini tidak pernah diharapkan; bila terjadi, request tetap
// dikirim tanpa header telemetry itu.
func injectPropagationHeaders(req *http.Request) {
	_ = observability.InjectPropagationHeaders(req.Header,
		observability.CorrelationFromContext(req.Context()),
		observability.TraceContextFromContext(req.Context()))
}

func (e *HTTPWorkerExecutor) doJSON(ctx context.Context, path string, payload any, dst any) error {
	body, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, e.BaseURL+path, bytes.NewReader(body))
	if err != nil {
		return fmt.Errorf("%w: %w", ErrWorkerUnavailable, err)
	}
	req.Header.Set("Content-Type", "application/json")
	if e.Token != "" {
		req.Header.Set("Authorization", "Bearer "+e.Token)
	}
	injectPropagationHeaders(req)
	resp, err := e.client().Do(req)
	if err != nil {
		return fmt.Errorf("%w: %w", ErrWorkerUnavailable, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		return fmt.Errorf("%w: worker status %d", ErrWorkerUnavailable, resp.StatusCode)
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxWorkerResponseBytes+1))
	if err != nil {
		return fmt.Errorf("%w: %w", ErrWorkerUnavailable, err)
	}
	if len(raw) > maxWorkerResponseBytes {
		return fmt.Errorf("%w: %w: worker response too large", errs.ErrResourceExhausted, ErrWorkerUnavailable)
	}
	if err := json.Unmarshal(raw, dst); err != nil {
		return fmt.Errorf("%w: %w", ErrWorkerUnavailable, err)
	}
	return nil
}

// Chat menjalankan satu generation non-stream di worker.
func (e *HTTPWorkerExecutor) Chat(ctx context.Context, _ CapabilityDescriptor, prompt string, maxTokens int, sessionID string) (text string, usage Usage, err error) {
	var out struct {
		Text  string `json:"text"`
		Usage Usage  `json:"usage"`
	}
	if e.Tracer != nil {
		var span *observability.Span
		ctx, span = e.Tracer.Start(ctx, observability.StageWorkerRPC)
		defer func() { span.EndWithCategory(err, gatewaySpanCategory(err)) }()
	}
	err = e.doJSON(ctx, "/worker/chat", workerChatRequest{Prompt: prompt, MaxTokens: maxTokens, SessionID: sessionID}, &out)
	if err != nil {
		return "", Usage{}, err
	}
	return out.Text, out.Usage, nil
}

// ChatStream menjalankan satu generation streaming di worker. Delta
// diteruskan apa adanya; event error worker menjadi error executor.
func (e *HTTPWorkerExecutor) ChatStream(ctx context.Context, _ CapabilityDescriptor, prompt string, maxTokens int, sessionID string, emit func(delta string) error) (usage Usage, err error) {
	if e.Tracer != nil {
		var span *observability.Span
		ctx, span = e.Tracer.Start(ctx, observability.StageWorkerRPC)
		defer func() { span.EndWithCategory(err, gatewaySpanCategory(err)) }()
	}
	body, err := json.Marshal(workerChatRequest{Prompt: prompt, MaxTokens: maxTokens, SessionID: sessionID})
	if err != nil {
		return Usage{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, e.BaseURL+"/worker/chat/stream", bytes.NewReader(body))
	if err != nil {
		return Usage{}, fmt.Errorf("%w: %w", ErrWorkerUnavailable, err)
	}
	req.Header.Set("Content-Type", "application/json")
	if e.Token != "" {
		req.Header.Set("Authorization", "Bearer "+e.Token)
	}
	injectPropagationHeaders(req)
	resp, err := e.client().Do(req)
	if err != nil {
		return Usage{}, fmt.Errorf("%w: %w", ErrWorkerUnavailable, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		return Usage{}, fmt.Errorf("%w: worker status %d", ErrWorkerUnavailable, resp.StatusCode)
	}
	reader := bufio.NewReader(io.LimitReader(resp.Body, maxWorkerResponseBytes))
	for {
		line, err := reader.ReadString('\n')
		if line != "" {
			usage, done, parseErr := e.parseStreamLine(strings.TrimRight(line, "\n"), emit)
			if parseErr != nil {
				return Usage{}, parseErr
			}
			if done {
				return usage, nil
			}
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				return Usage{}, fmt.Errorf("%w: worker stream ended without terminal event", ErrWorkerUnavailable)
			}
			return Usage{}, fmt.Errorf("%w: %w", ErrWorkerUnavailable, err)
		}
	}
}

func (e *HTTPWorkerExecutor) parseStreamLine(line string, emit func(string) error) (Usage, bool, error) {
	line = strings.TrimSpace(line)
	if line == "" || strings.HasPrefix(line, ":") {
		return Usage{}, false, nil
	}
	if strings.HasPrefix(line, "event:") {
		// Baris event berikutnya (data:) membawa detail; abaikan nama event.
		return Usage{}, false, nil
	}
	dataLine, ok := strings.CutPrefix(line, "data:")
	if !ok {
		return Usage{}, false, fmt.Errorf("%w: malformed worker stream line", ErrWorkerUnavailable)
	}
	dataLine = strings.TrimSpace(dataLine)
	var msg struct {
		Delta string `json:"delta"`
		Done  bool   `json:"done"`
		Usage *Usage `json:"usage,omitempty"`
		Error *struct {
			Code string `json:"code"`
		} `json:"error,omitempty"`
	}
	if err := json.Unmarshal([]byte(dataLine), &msg); err != nil {
		return Usage{}, false, fmt.Errorf("%w: %w", ErrWorkerUnavailable, err)
	}
	if msg.Error != nil {
		return Usage{}, false, fmt.Errorf("%w: worker stream error %s", ErrWorkerUnavailable, msg.Error.Code)
	}
	if msg.Done {
		usage := Usage{}
		if msg.Usage != nil {
			usage = *msg.Usage
		}
		return usage, true, nil
	}
	if msg.Delta != "" {
		if err := emit(msg.Delta); err != nil {
			return Usage{}, false, err
		}
	}
	return Usage{}, false, nil
}

// Embed menjalankan embedding di worker.
func (e *HTTPWorkerExecutor) Embed(ctx context.Context, _ CapabilityDescriptor, inputs []string) (vectors [][]float64, err error) {
	var out struct {
		Vectors [][]float64 `json:"vectors"`
	}
	if e.Tracer != nil {
		var span *observability.Span
		ctx, span = e.Tracer.Start(ctx, observability.StageWorkerRPC)
		defer func() { span.EndWithCategory(err, gatewaySpanCategory(err)) }()
	}
	if err = e.doJSON(ctx, "/worker/embed", workerEmbedRequest{Inputs: inputs}, &out); err != nil {
		return nil, err
	}
	return out.Vectors, nil
}

// WorkerHandlerConfig mengontrol handler server worker.
type WorkerHandlerConfig struct {
	Chat         ChatBackend
	Embed        EmbedBackend
	Token        string
	MaxBodyBytes int64
	// Tracer, bila diisi, merekam span server worker.rpc per request
	// setelah autentikasi token lolos. Konteks trace dari header masuk
	// tetap diteruskan ke backend meski tracer nil.
	Tracer *observability.Tracer
}

func (c WorkerHandlerConfig) withDefaults() WorkerHandlerConfig {
	if c.MaxBodyBytes == 0 {
		c.MaxBodyBytes = 1 << 20
	}
	return c
}

// NewWorkerHandler membuat handler HTTP sisi worker. Backend nil untuk
// suatu operasi menjawab 501 terstruktur. Token, bila diisi, mewajibkan
// Bearer yang sama (banding waktu-konstan) — untuk transport tanpa TLS;
// deployment remote tetap wajib TLS/mTLS di depan handler ini.
func NewWorkerHandler(cfg WorkerHandlerConfig) (http.Handler, error) {
	if cfg.Chat == nil && cfg.Embed == nil {
		return nil, fmt.Errorf("%w: worker handler needs at least one backend", errs.ErrInvalidArgument)
	}
	cfg = cfg.withDefaults()
	if cfg.MaxBodyBytes < 0 {
		return nil, fmt.Errorf("%w: worker handler max body bytes must be non-negative", errs.ErrInvalidArgument)
	}
	h := &workerHandler{cfg: cfg}
	mux := http.NewServeMux()
	mux.HandleFunc("/worker/chat", h.requireToken(h.withPropagation(h.handleChat)))
	mux.HandleFunc("/worker/chat/stream", h.requireToken(h.withPropagation(h.handleChatStream)))
	mux.HandleFunc("/worker/embed", h.requireToken(h.withPropagation(h.handleEmbed)))
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"status":"ok"}`)
	})
	return mux, nil
}

type workerHandler struct{ cfg WorkerHandlerConfig }

func (h *workerHandler) requireToken(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if h.cfg.Token != "" {
			got := strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer ")
			if subtle.ConstantTimeCompare([]byte(got), []byte(h.cfg.Token)) != 1 {
				w.Header().Set("WWW-Authenticate", "Bearer")
				writeWorkerError(w, http.StatusUnauthorized, "unauthorized")
				return
			}
		}
		next(w, r)
	}
}

// withPropagation mengekstrak header propagasi dari upstream yang
// terautentikasi (middleware ini berjalan di dalam requireToken) ke
// konteks request, dan bila tracer terpasang merekam span server
// worker.rpc dengan status HTTP sebagai hasil akhir. Header yang rusak
// menjatuhkan telemetry saja; request tetap dilayani dengan konteks asli.
func (h *workerHandler) withPropagation(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		ctx := r.Context()
		if corr, tc, err := observability.ExtractPropagationHeaders(r.Header); err == nil {
			if corrCtx, err := observability.WithCorrelation(ctx, corr); err == nil {
				ctx = corrCtx
			}
			if !tc.IsZero() {
				if traceCtx, err := observability.WithTraceContext(ctx, tc); err == nil {
					ctx = traceCtx
				}
			}
		}
		if h.cfg.Tracer == nil {
			next(w, r.WithContext(ctx))
			return
		}
		var span *observability.Span
		ctx, span = h.cfg.Tracer.Start(ctx, observability.StageWorkerRPC)
		rec := &statusRecorder{ResponseWriter: w, status: http.StatusOK}
		defer func() {
			category, spanErr := workerStatusSpan(rec.status)
			span.EndWithCategory(spanErr, category)
		}()
		next(rec, r.WithContext(ctx))
	}
}

// workerStatusSpan memetakan status HTTP worker ke error dan kategori
// span. Error ini tidak pernah ditulis ke respons klien.
func workerStatusSpan(status int) (observability.ErrorCategory, error) {
	if status < 400 {
		return observability.ErrorCategoryNone, nil
	}
	category := observability.ErrorCategoryInvalidArgument
	switch {
	case status == http.StatusUnauthorized || status == http.StatusForbidden:
		category = observability.ErrorCategoryUnauthorized
	case status == http.StatusNotFound:
		category = observability.ErrorCategoryNotFound
	case status == http.StatusTooManyRequests:
		category = observability.ErrorCategoryResourceExhausted
	case status >= 500:
		category = observability.ErrorCategoryUnavailable
	}
	return category, fmt.Errorf("%w: worker handler status %d", ErrWorkerUnavailable, status)
}

// statusRecorder menangkap status HTTP pertama untuk klasifikasi span.
type statusRecorder struct {
	http.ResponseWriter
	status      int
	wroteHeader bool
}

func (r *statusRecorder) WriteHeader(status int) {
	if !r.wroteHeader {
		r.status = status
		r.wroteHeader = true
	}
	r.ResponseWriter.WriteHeader(status)
}

func (r *statusRecorder) Write(payload []byte) (int, error) {
	if !r.wroteHeader {
		r.wroteHeader = true
	}
	return r.ResponseWriter.Write(payload)
}

// Flush mengimplementasikan http.Flusher agar handler stream tetap dapat
// melakukan type assertion pada writer pembungkus ini.
func (r *statusRecorder) Flush() {
	if flusher, ok := r.ResponseWriter.(http.Flusher); ok {
		flusher.Flush()
	}
}

// Unwrap mengembalikan writer asli untuk http.ResponseController.
func (r *statusRecorder) Unwrap() http.ResponseWriter { return r.ResponseWriter }

func writeWorkerError(w http.ResponseWriter, status int, code string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]string{"message": code, "code": code},
	})
}

func (h *workerHandler) decode(w http.ResponseWriter, r *http.Request, dst any) bool {
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, h.cfg.MaxBodyBytes))
	if err != nil {
		writeWorkerError(w, http.StatusRequestEntityTooLarge, "request_too_large")
		return false
	}
	dec := json.NewDecoder(bytes.NewReader(body))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		writeWorkerError(w, http.StatusBadRequest, "invalid_json")
		return false
	}
	return true
}

func (h *workerHandler) handleChat(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeWorkerError(w, http.StatusMethodNotAllowed, "method_not_allowed")
		return
	}
	if h.cfg.Chat == nil {
		writeWorkerError(w, http.StatusNotImplemented, "chat_not_supported")
		return
	}
	var req workerChatRequest
	if !h.decode(w, r, &req) {
		return
	}
	text, usage, err := h.cfg.Chat.Generate(r.Context(), req.Prompt, req.MaxTokens)
	if err != nil {
		writeWorkerError(w, http.StatusBadGateway, "worker_error")
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{"text": text, "usage": usage.normalized()})
}

func (h *workerHandler) handleChatStream(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeWorkerError(w, http.StatusMethodNotAllowed, "method_not_allowed")
		return
	}
	if h.cfg.Chat == nil {
		writeWorkerError(w, http.StatusNotImplemented, "chat_not_supported")
		return
	}
	var req workerChatRequest
	if !h.decode(w, r, &req) {
		return
	}
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeWorkerError(w, http.StatusInternalServerError, "streaming_unsupported")
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	flusher.Flush()
	emit := func(delta string) error {
		data, err := json.Marshal(map[string]string{"delta": delta})
		if err != nil {
			return err
		}
		if _, err := fmt.Fprintf(w, "data: %s\n\n", data); err != nil {
			return err
		}
		flusher.Flush()
		return nil
	}
	usage, err := h.cfg.Chat.GenerateStream(r.Context(), req.Prompt, req.MaxTokens, emit)
	if err != nil {
		data, _ := json.Marshal(map[string]any{"error": map[string]string{"code": "worker_error"}})
		_, _ = fmt.Fprintf(w, "event: error\ndata: %s\n\n", data)
		flusher.Flush()
		return
	}
	data, _ := json.Marshal(map[string]any{"done": true, "usage": usage.normalized()})
	_, _ = fmt.Fprintf(w, "data: %s\n\n", data)
	flusher.Flush()
}

func (h *workerHandler) handleEmbed(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeWorkerError(w, http.StatusMethodNotAllowed, "method_not_allowed")
		return
	}
	if h.cfg.Embed == nil {
		writeWorkerError(w, http.StatusNotImplemented, "embed_not_supported")
		return
	}
	var req workerEmbedRequest
	if !h.decode(w, r, &req) {
		return
	}
	vectors, err := h.cfg.Embed.Embed(r.Context(), req.Inputs)
	if err != nil {
		writeWorkerError(w, http.StatusBadGateway, "worker_error")
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{"vectors": vectors})
}
