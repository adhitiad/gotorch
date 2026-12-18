package serving

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"time"
)

// serveChatStream mengirim respons chat streaming sebagai SSE berbentuk
// OpenAI subset: chunk chat.completion.chunk per delta, chunk final dengan
// finish_reason, lalu "data: [DONE]". Kegagalan setelah stream mulai dikirim
// sebagai event error generik tanpa [DONE] (detail inferencer tidak
// dipantulkan mentah ke klien, konsisten dengan handleInferStream).
func (s *Server) serveChatStream(w http.ResponseWriter, r *http.Request, ctx context.Context, modelID string, input any) {
	if s.stream == nil {
		writeChatError(w, http.StatusNotImplemented, "invalid_request_error", "streaming_not_supported", "streaming is not supported by this inferencer")
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(http.StatusOK)
	controller := http.NewResponseController(w)
	_ = controller.Flush()

	baseID := "chatcmpl-" + requestID(w)
	created := time.Now().Unix()
	var written int64
	writeEvent := func(event string, payload any) error {
		return writeChatSSEEvent(w, controller, event, payload, &written, s.cfg.MaxResponseBytes)
	}
	emit := func(v any) error {
		text, _, err := chatOutputText(v)
		if err != nil {
			return err
		}
		if text == "" {
			return nil
		}
		return writeEvent("", chatChunkOut{
			ID: baseID, Object: "chat.completion.chunk", Created: created, Model: modelID,
			Choices: []chatChoiceOut{{Index: 0, Delta: &chatDelta{Content: text}}},
		})
	}
	if err := s.stream.InferStream(ctx, input, emit); err != nil {
		_ = writeEvent("error", chatErrorEnvelope{Error: chatErrorObject{
			Message: "inference failed", Type: "api_error", Code: "inference_failed",
		}})
		return
	}
	finish := "stop"
	if err := writeEvent("", chatChunkOut{
		ID: baseID, Object: "chat.completion.chunk", Created: created, Model: modelID,
		Choices: []chatChoiceOut{{Index: 0, Delta: &chatDelta{}, FinishReason: &finish}},
	}); err != nil {
		return
	}
	_, _ = w.Write([]byte("data: [DONE]\n\n"))
	_ = controller.Flush()
}

func writeChatSSEEvent(w http.ResponseWriter, controller *http.ResponseController, event string, payload any, written *int64, limit int64) error {
	var buf strings.Builder
	if event != "" {
		buf.WriteString("event: ")
		buf.WriteString(event)
		buf.WriteString("\n")
	}
	data, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	buf.WriteString("data: ")
	buf.Write(data)
	buf.WriteString("\n\n")
	line := buf.String()
	if limit > 0 && *written+int64(len(line)) > limit {
		return errResponseTooLarge
	}
	n, err := w.Write([]byte(line))
	*written += int64(n)
	if err != nil {
		return err
	}
	return controller.Flush()
}
