package gateway

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"strings"
)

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

// validateChatRequest menegakkan batas yang sama dengan handler gateway
// pada permukaan worker: handler ini dapat dijangkau langsung tanpa router,
// jadi prompt kosong/terlalu besar dan max_tokens di luar rentang ditolak
// sebelum menyentuh backend.
func (h *workerHandler) validateChatRequest(w http.ResponseWriter, req workerChatRequest) bool {
	if strings.TrimSpace(req.Prompt) == "" {
		writeWorkerError(w, http.StatusBadRequest, "invalid_request")
		return false
	}
	if len(req.Prompt) > h.cfg.MaxPromptBytes {
		writeWorkerError(w, http.StatusRequestEntityTooLarge, "request_too_large")
		return false
	}
	if req.MaxTokens < 1 || req.MaxTokens > h.cfg.MaxTokensCap {
		writeWorkerError(w, http.StatusBadRequest, "invalid_max_tokens")
		return false
	}
	return true
}

func (h *workerHandler) validateEmbedRequest(w http.ResponseWriter, req workerEmbedRequest) bool {
	if len(req.Inputs) == 0 {
		writeWorkerError(w, http.StatusBadRequest, "invalid_request")
		return false
	}
	if len(req.Inputs) > h.cfg.MaxEmbedInputs {
		writeWorkerError(w, http.StatusRequestEntityTooLarge, "request_too_large")
		return false
	}
	for _, input := range req.Inputs {
		if strings.TrimSpace(input) == "" {
			writeWorkerError(w, http.StatusBadRequest, "invalid_request")
			return false
		}
		if len(input) > h.cfg.MaxEmbedInputBytes {
			writeWorkerError(w, http.StatusRequestEntityTooLarge, "request_too_large")
			return false
		}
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
	if !h.validateChatRequest(w, req) {
		return
	}
	text, usage, err := h.cfg.Chat.Generate(r.Context(), req.Prompt, req.MaxTokens)
	if err != nil {
		writeWorkerError(w, http.StatusBadGateway, "worker_error")
		return
	}
	if int64(len(text)) > h.cfg.MaxResponseBytes {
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
	if !h.validateChatRequest(w, req) {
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
	// Stream worker memakai sseWriter yang sama dengan gateway utama:
	// batas byte respons total (MaxResponseBytes), serialisasi write
	// lewat mutex, dan write deadline yang dipasang watcher saat ctx
	// request batal — sehingga klien lambat yang berhenti membaca
	// tidak menahan handler/backend selamanya di dalam Write.
	sw := &sseWriter{w: w, flusher: flusher, max: h.cfg.MaxResponseBytes, ctx: r.Context()}
	defer sw.disarmWriteDeadlineWatcher()
	emit := func(delta string) error {
		sw.mu.Lock()
		defer sw.mu.Unlock()
		sw.bytes += int64(len(delta))
		if sw.max > 0 && sw.bytes > sw.max {
			sw.tooBig = true
			return errResponseTooLarge
		}
		return sw.writeEventLocked("", map[string]string{"delta": delta})
	}
	usage, err := h.cfg.Chat.GenerateStream(r.Context(), req.Prompt, req.MaxTokens, emit)
	if err != nil {
		_ = sw.writeEvent("error", map[string]any{"error": map[string]string{"code": "worker_error"}})
		return
	}
	_ = sw.writeEvent("", map[string]any{"done": true, "usage": usage.normalized()})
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
	if !h.validateEmbedRequest(w, req) {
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
