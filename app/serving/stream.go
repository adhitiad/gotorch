package serving

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
)

// StreamInferencer adalah kontrak opsional untuk respons streaming. Implementasi
// harus berhenti saat ctx dibatalkan atau emit mengembalikan error.
type StreamInferencer interface {
	InferStream(ctx context.Context, input any, emit func(any) error) error
}

var errResponseTooLarge = errors.New("serving: response too large")

type streamEvent struct {
	RequestID string `json:"request_id"`
	Output    any    `json:"output,omitempty"`
	Done      bool   `json:"done,omitempty"`
	Error     string `json:"error,omitempty"`
}

func (s *Server) handleInferStream(w http.ResponseWriter, r *http.Request) {
	reqID := requestID(w)
	if !requireMethod(w, r, http.MethodPost, reqID) {
		return
	}
	if !s.ready.Load() {
		writeJSON(w, http.StatusServiceUnavailable, map[string]any{"error": "model not ready", "request_id": reqID})
		return
	}
	if s.stream == nil {
		writeJSON(w, http.StatusNotImplemented, map[string]any{"error": "streaming is not supported by this inferencer", "request_id": reqID})
		return
	}
	req, err := decodeInferRequest(w, r, s.cfg.MaxBodyBytes)
	if err != nil {
		writeJSON(w, decodeErrorStatus(err), map[string]any{"error": "invalid request: " + err.Error(), "request_id": reqID})
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), s.cfg.RequestTimeout)
	defer cancel()
	w.Header().Set("Content-Type", "application/x-ndjson")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(http.StatusOK)
	controller := http.NewResponseController(w)
	// Kirim header lebih awal agar klien dapat mulai membaca dan pembatalan
	// terdeteksi sebelum token pertama tersedia.
	_ = controller.Flush()
	var written int64
	emit := func(v any) error {
		return writeStreamEvent(w, controller, reqID, streamEvent{Output: v}, &written, s.cfg.MaxResponseBytes)
	}
	if err := s.stream.InferStream(ctx, req.Input, emit); err != nil {
		_ = writeStreamEvent(w, controller, reqID, streamEvent{Error: "inference failed"}, &written, s.cfg.MaxResponseBytes)
		return
	}
	_ = writeStreamEvent(w, controller, reqID, streamEvent{Done: true}, &written, s.cfg.MaxResponseBytes)
}

func writeStreamEvent(w http.ResponseWriter, controller *http.ResponseController, reqID string, event streamEvent, written *int64, limit int64) error {
	event.RequestID = reqID
	var buf bytes.Buffer
	if err := json.NewEncoder(&buf).Encode(event); err != nil {
		return err
	}
	if limit > 0 && *written+int64(buf.Len()) > limit {
		return errResponseTooLarge
	}
	n, err := w.Write(buf.Bytes())
	*written += int64(n)
	if err != nil {
		return err
	}
	return controller.Flush()
}
