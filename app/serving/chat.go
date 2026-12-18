package serving

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/observability"
)

// Berkas ini mengimplementasikan subset /v1/chat/completions berbentuk
// OpenAI pada layer serving TASK_9, dengan cakupan persis yang sama seperti
// permukaan gateway TASK_17 (src/gateway): skema request messages/max_tokens/
// stream/sampling, respons chat.completion(.chunk), SSE stream:true, dan
// envelope error {error:{message,type,code}}. Ini BUKAN kompatibilitas
// OpenAI penuh: content hanya string, parameter sampling divalidasi lalu
// diabaikan (sampling adalah konfigurasi konstruksi inferencer), dan usage
// hanya terisi dari generated_tokens yang benar-benar dikembalikan
// inferencer (prompt_tokens tidak diukur lapisan ini dan tetap 0).
// Lihat docs/public/guides/SERVING_API.md §Compatibility scope.

const maxChatMessages = 128

type chatMessageIn struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// chatStopValues menerima string atau array string untuk field stop dan
// memvalidasinya; nilainya tidak dipakai pada subset ini.
type chatStopValues struct{ values []string }

func (s *chatStopValues) UnmarshalJSON(data []byte) error {
	if len(data) == 0 || string(data) == "null" {
		return nil
	}
	var one string
	if err := json.Unmarshal(data, &one); err == nil {
		s.values = []string{one}
		return nil
	}
	var many []string
	if err := json.Unmarshal(data, &many); err != nil {
		return errors.New("serving: stop must be a string or string array")
	}
	s.values = many
	return nil
}

func (s chatStopValues) validate() error {
	if len(s.values) > 16 {
		return errors.New("serving: too many stop values")
	}
	for _, v := range s.values {
		if len(v) > 128 {
			return errors.New("serving: stop value too long")
		}
	}
	return nil
}

type chatRequestIn struct {
	Model            string          `json:"model"`
	Messages         []chatMessageIn `json:"messages"`
	MaxTokens        *int            `json:"max_tokens"`
	Stream           bool            `json:"stream"`
	Temperature      *float64        `json:"temperature"`
	TopP             *float64        `json:"top_p"`
	N                *int            `json:"n"`
	Stop             chatStopValues  `json:"stop"`
	PresencePenalty  *float64        `json:"presence_penalty"`
	FrequencyPenalty *float64        `json:"frequency_penalty"`
	Seed             *int64          `json:"seed"`
	User             string          `json:"user"`
}

type chatDelta struct {
	Role    string `json:"role,omitempty"`
	Content string `json:"content,omitempty"`
}

type chatChoiceOut struct {
	Index        int            `json:"index"`
	Message      *chatMessageIn `json:"message,omitempty"`
	Delta        *chatDelta     `json:"delta,omitempty"`
	FinishReason *string        `json:"finish_reason"`
}

type chatUsageOut struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

type chatCompletionOut struct {
	ID      string          `json:"id"`
	Object  string          `json:"object"`
	Created int64           `json:"created"`
	Model   string          `json:"model"`
	Choices []chatChoiceOut `json:"choices"`
	Usage   chatUsageOut    `json:"usage"`
}

type chatChunkOut struct {
	ID      string          `json:"id"`
	Object  string          `json:"object"`
	Created int64           `json:"created"`
	Model   string          `json:"model"`
	Choices []chatChoiceOut `json:"choices"`
}

type chatErrorObject struct {
	Message string `json:"message"`
	Type    string `json:"type"`
	Code    string `json:"code"`
}

type chatErrorEnvelope struct {
	Error chatErrorObject `json:"error"`
}

func writeChatError(w http.ResponseWriter, status int, errType, code, message string) {
	writeJSON(w, status, chatErrorEnvelope{Error: chatErrorObject{
		Message: message, Type: errType, Code: code,
	}})
}

type chatFailure struct {
	status  int
	errType string
	code    string
	message string
}

func decodeChatRequest(w http.ResponseWriter, r *http.Request, maxBytes int64) (chatRequestIn, error) {
	var req chatRequestIn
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

// validateChatMessages memeriksa isi messages dan sampling subset, lalu
// merakit prompt teks "role: content" per baris (meniru permukaan gateway).
func validateChatMessages(req *chatRequestIn, maxPromptBytes int64) (string, *chatFailure) {
	fail := func(status int, code, message string) *chatFailure {
		return &chatFailure{status: status, errType: "invalid_request_error", code: code, message: message}
	}
	if len(req.Messages) == 0 {
		return "", fail(http.StatusBadRequest, "invalid_messages", "messages must not be empty")
	}
	if len(req.Messages) > maxChatMessages {
		return "", fail(http.StatusRequestEntityTooLarge, "request_too_large", "too many messages")
	}
	if req.N != nil && *req.N != 1 {
		return "", fail(http.StatusBadRequest, "unsupported_n", "only n=1 is supported")
	}
	if req.Temperature != nil && (*req.Temperature < 0 || *req.Temperature > 2) {
		return "", fail(http.StatusBadRequest, "invalid_temperature", "temperature out of range")
	}
	if req.TopP != nil && (*req.TopP < 0 || *req.TopP > 1) {
		return "", fail(http.StatusBadRequest, "invalid_top_p", "top_p out of range")
	}
	if err := req.Stop.validate(); err != nil {
		return "", fail(http.StatusBadRequest, "invalid_stop", "invalid stop values")
	}
	if req.MaxTokens != nil && *req.MaxTokens < 1 {
		return "", fail(http.StatusBadRequest, "invalid_max_tokens", "max_tokens out of range")
	}
	lines := make([]string, 0, len(req.Messages))
	totalBytes := 0
	for _, msg := range req.Messages {
		switch msg.Role {
		case "system", "user", "assistant":
		default:
			return "", fail(http.StatusBadRequest, "invalid_role", "unsupported message role")
		}
		if strings.TrimSpace(msg.Content) == "" {
			return "", fail(http.StatusBadRequest, "invalid_messages", "message content must not be empty")
		}
		totalBytes += len(msg.Role) + 2 + len(msg.Content) + 1
		if maxPromptBytes > 0 && int64(totalBytes) > maxPromptBytes {
			return "", fail(http.StatusRequestEntityTooLarge, "request_too_large", "prompt too large")
		}
		lines = append(lines, msg.Role+": "+msg.Content)
	}
	prompt := strings.Join(lines, "\n")
	if req.Messages[len(req.Messages)-1].Role != "assistant" {
		prompt += "\nassistant:"
	}
	if maxPromptBytes > 0 && int64(len(prompt)) > maxPromptBytes {
		return "", fail(http.StatusRequestEntityTooLarge, "request_too_large", "prompt too large")
	}
	return prompt, nil
}

// chatOutputText mengekstrak teks asisten dan (bila inferencer benar-benar
// melaporkannya lewat generated_tokens) jumlah token selesai dari output
// Inferencer generik. Bentuk yang didukung: string, []byte, map dengan
// field "text" string (konvensi adapter existing), selain itu JSON output.
func chatOutputText(v any) (string, int, error) {
	switch out := v.(type) {
	case string:
		return out, 0, nil
	case []byte:
		return string(out), 0, nil
	case map[string]any:
		if text, ok := out["text"].(string); ok {
			return text, chatGeneratedTokens(out), nil
		}
	}
	data, err := json.Marshal(v)
	if err != nil {
		return "", 0, err
	}
	return string(data), 0, nil
}

func chatGeneratedTokens(m map[string]any) int {
	switch n := m["generated_tokens"].(type) {
	case int:
		if n > 0 {
			return n
		}
	case int64:
		if n > 0 {
			return int(n)
		}
	case float64:
		if n > 0 {
			return int(n)
		}
	case uint64:
		if n > 0 {
			return int(n)
		}
	}
	return 0
}

func chatFinishReason(completionTokens int, maxTokens *int) string {
	if maxTokens != nil && *maxTokens > 0 && completionTokens >= *maxTokens && completionTokens > 0 {
		return "length"
	}
	return "stop"
}

func (s *Server) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	reqID := requestID(w)
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		writeChatError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "method not allowed")
		return
	}
	if !s.ready.Load() {
		writeChatError(w, http.StatusServiceUnavailable, "api_error", "model_not_ready", "model not ready")
		return
	}
	var req chatRequestIn
	var err error
	if s.cfg.Tracer != nil {
		ctx, span := s.cfg.Tracer.Start(r.Context(), observability.StageTransfer)
		req, err = decodeChatRequest(w, r.WithContext(ctx), s.cfg.MaxBodyBytes)
		span.End(err)
	} else {
		req, err = decodeChatRequest(w, r, s.cfg.MaxBodyBytes)
	}
	if err != nil {
		writeChatError(w, decodeErrorStatus(err), "invalid_request_error", "invalid_request", "invalid request")
		return
	}
	prompt, failure := validateChatMessages(&req, s.cfg.MaxBodyBytes)
	if failure != nil {
		writeChatError(w, failure.status, failure.errType, failure.code, failure.message)
		return
	}
	model, ok := s.defaultModel()
	if req.Model != "" {
		model, ok = s.modelByID(req.Model)
	}
	if !ok {
		writeChatError(w, http.StatusNotFound, "invalid_request_error", "model_not_found", "model not found")
		return
	}
	input := map[string]any{
		"prompt":   prompt,
		"messages": req.Messages,
	}
	if req.MaxTokens != nil {
		input["max_tokens"] = *req.MaxTokens
	}
	ctx, cancel := context.WithTimeout(r.Context(), s.cfg.RequestTimeout)
	defer cancel()

	if req.Stream {
		s.serveChatStream(w, r, ctx, model.ModelID, input)
		return
	}
	out, err := s.infer.Infer(ctx, input)
	if err != nil {
		writeChatInferError(w, ctx, err)
		return
	}
	text, completionTokens, err := chatOutputText(out)
	if err != nil {
		writeChatError(w, http.StatusBadGateway, "api_error", "inference_failed", "inference failed")
		return
	}
	finish := chatFinishReason(completionTokens, req.MaxTokens)
	writeJSONLimited(w, http.StatusOK, chatCompletionOut{
		ID:      "chatcmpl-" + reqID,
		Object:  "chat.completion",
		Created: time.Now().Unix(),
		Model:   model.ModelID,
		Choices: []chatChoiceOut{{
			Index:        0,
			Message:      &chatMessageIn{Role: "assistant", Content: text},
			FinishReason: &finish,
		}},
		Usage: chatUsageOut{
			PromptTokens:     0,
			CompletionTokens: completionTokens,
			TotalTokens:      completionTokens,
		},
	}, s.cfg.MaxResponseBytes)
}

func writeChatInferError(w http.ResponseWriter, ctx context.Context, err error) {
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) || ctx.Err() != nil {
		writeChatError(w, http.StatusRequestTimeout, "invalid_request_error", "request_timeout", "request timeout")
		return
	}
	writeChatError(w, http.StatusBadGateway, "api_error", "inference_failed", "inference failed")
}
