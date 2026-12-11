package gateway

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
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
