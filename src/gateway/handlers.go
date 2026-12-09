package gateway

import (
	"context"
	"fmt"
	"math"
	"net/http"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// --- /v1/models ---

type capabilitiesJSON struct {
	Chat       bool `json:"chat"`
	Embeddings bool `json:"embeddings"`
}

type modelJSON struct {
	ID           string           `json:"id"`
	Object       string           `json:"object"`
	OwnedBy      string           `json:"owned_by"`
	Capabilities capabilitiesJSON `json:"capabilities"`
	ContextLimit int              `json:"context_limit,omitempty"`
	Quantization string           `json:"quantization,omitempty"`
	Platform     string           `json:"platform,omitempty"`
}

func toModelJSON(m Model) modelJSON {
	return modelJSON{
		ID:      m.ID,
		Object:  "model",
		OwnedBy: m.ownedBy(),
		Capabilities: capabilitiesJSON{
			Chat:       m.Chat != nil,
			Embeddings: m.Embed != nil,
		},
		ContextLimit: m.ContextLimit,
		Quantization: m.Quantization,
		Platform:     m.Platform,
	}
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet) {
		return
	}
	if !s.requireScope(w, r, ScopeModelsRead, "models.read") {
		return
	}
	identity, _ := identityFrom(r)
	data := make([]modelJSON, 0, len(s.order))
	for _, id := range s.order {
		if !s.tenantModelAllowed(identity, id) {
			continue
		}
		data = append(data, toModelJSON(s.models[id]))
	}
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": data})
}

func (s *Server) handleModelByID(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodGet) {
		return
	}
	if !s.requireScope(w, r, ScopeModelsRead, "models.read") {
		return
	}
	id := strings.TrimPrefix(r.URL.Path, "/v1/models/")
	if id == "" || strings.Contains(id, "/") {
		writeError(w, r, http.StatusNotFound, "invalid_request_error", "model_not_found", "model not found")
		return
	}
	m, ok := s.models[id]
	identity, _ := identityFrom(r)
	if !ok || !s.tenantModelAllowed(identity, id) {
		// Tenant tanpa akses melihat 404 yang sama seperti model tak ada.
		writeError(w, r, http.StatusNotFound, "invalid_request_error", "model_not_found", "model not found")
		return
	}
	writeJSON(w, http.StatusOK, toModelJSON(m))
}

// --- /v1/chat/completions ---

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatRequest struct {
	Model            string        `json:"model"`
	Messages         []chatMessage `json:"messages"`
	MaxTokens        *int          `json:"max_tokens"`
	Stream           bool          `json:"stream"`
	Temperature      *float64      `json:"temperature"`
	TopP             *float64      `json:"top_p"`
	N                *int          `json:"n"`
	Stop             stopValues    `json:"stop"`
	PresencePenalty  *float64      `json:"presence_penalty"`
	FrequencyPenalty *float64      `json:"frequency_penalty"`
	Seed             *int64        `json:"seed"`
	User             string        `json:"user"`
}

// stopValues menerima string atau array string (divalidasi, lalu diabaikan
// pada subset ini — lihat dokumentasi paket).
type stopValues struct{ values []string }

func (s *stopValues) UnmarshalJSON(data []byte) error {
	if len(data) == 0 || string(data) == "null" {
		return nil
	}
	var one string
	if err := unmarshalStrict(data, &one); err == nil {
		s.values = []string{one}
		return nil
	}
	var many []string
	if err := unmarshalStrict(data, &many); err != nil {
		return fmt.Errorf("%w: stop must be a string or string array", errs.ErrInvalidArgument)
	}
	s.values = many
	return nil
}

func (s stopValues) validate() error {
	if len(s.values) > 16 {
		return fmt.Errorf("%w: too many stop values", errs.ErrInvalidArgument)
	}
	for _, v := range s.values {
		if len(v) > 128 {
			return fmt.Errorf("%w: stop value too long", errs.ErrInvalidArgument)
		}
	}
	return nil
}

func unmarshalStrict(data []byte, dst any) error {
	dec := decoderFor(data)
	return dec.Decode(dst)
}

func (s *Server) validateChatRequest(w http.ResponseWriter, r *http.Request, req *chatRequest) (prompt string, maxTokens int, ok bool) {
	fail := func(status int, code, message string) (string, int, bool) {
		writeError(w, r, status, "invalid_request_error", code, message)
		return "", 0, false
	}
	if len(req.Messages) == 0 {
		return fail(http.StatusBadRequest, "invalid_messages", "messages must not be empty")
	}
	if len(req.Messages) > s.cfg.MaxMessages {
		return fail(http.StatusRequestEntityTooLarge, "request_too_large", "too many messages")
	}
	if req.N != nil && *req.N != 1 {
		return fail(http.StatusBadRequest, "unsupported_n", "only n=1 is supported")
	}
	if req.Temperature != nil && (*req.Temperature < 0 || *req.Temperature > 2) {
		return fail(http.StatusBadRequest, "invalid_temperature", "temperature out of range")
	}
	if req.TopP != nil && (*req.TopP < 0 || *req.TopP > 1) {
		return fail(http.StatusBadRequest, "invalid_top_p", "top_p out of range")
	}
	if err := req.Stop.validate(); err != nil {
		return fail(http.StatusBadRequest, "invalid_stop", "invalid stop values")
	}
	lines := make([]string, 0, len(req.Messages))
	totalBytes := 0
	for _, msg := range req.Messages {
		switch msg.Role {
		case "system", "user", "assistant":
		default:
			return fail(http.StatusBadRequest, "invalid_role", "unsupported message role")
		}
		if strings.TrimSpace(msg.Content) == "" {
			return fail(http.StatusBadRequest, "invalid_messages", "message content must not be empty")
		}
		totalBytes += len(msg.Role) + 2 + len(msg.Content) + 1
		if totalBytes > s.cfg.MaxPromptBytes {
			return fail(http.StatusRequestEntityTooLarge, "request_too_large", "prompt too large")
		}
		lines = append(lines, msg.Role+": "+msg.Content)
	}
	prompt = strings.Join(lines, "\n")
	if req.Messages[len(req.Messages)-1].Role != "assistant" {
		prompt += "\nassistant:"
	}
	if len(prompt) > s.cfg.MaxPromptBytes {
		return fail(http.StatusRequestEntityTooLarge, "request_too_large", "prompt too large")
	}
	maxTokens = s.cfg.DefaultMaxTokens
	if req.MaxTokens != nil {
		if *req.MaxTokens < 1 || *req.MaxTokens > s.cfg.MaxTokensCap {
			return fail(http.StatusBadRequest, "invalid_max_tokens", "max_tokens out of range")
		}
		maxTokens = *req.MaxTokens
	}
	return prompt, maxTokens, true
}

type chatChoice struct {
	Index        int          `json:"index"`
	Message      *chatMessage `json:"message,omitempty"`
	Delta        *deltaJSON   `json:"delta,omitempty"`
	FinishReason *string      `json:"finish_reason"`
}

type deltaJSON struct {
	Role    string `json:"role,omitempty"`
	Content string `json:"content,omitempty"`
}

func finishReason(usage Usage, maxTokens int) string {
	if maxTokens > 0 && usage.CompletionTokens >= maxTokens {
		return "length"
	}
	return "stop"
}

// parseSessionHeaders membaca header afinita sesi dan izin restart
// stream. X-Session-Id divalidasi dengan charset ID yang sama seperti
// model ID; X-Gateway-Allow-Restart hanya menerima nilai persis "true".
func parseSessionHeaders(w http.ResponseWriter, r *http.Request) (sessionID string, allowRestart, ok bool) {
	sessionID = r.Header.Get("X-Session-Id")
	if sessionID != "" && !validModelID(sessionID) {
		writeError(w, r, http.StatusBadRequest, "invalid_request_error", "invalid_session", "invalid session id")
		return "", false, false
	}
	switch r.Header.Get("X-Gateway-Allow-Restart") {
	case "":
		return sessionID, false, true
	case "true":
		return sessionID, true, true
	default:
		writeError(w, r, http.StatusBadRequest, "invalid_request_error", "invalid_restart_header", "invalid allow-restart header")
		return "", false, false
	}
}

func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	if !s.requireScope(w, r, ScopeChatCreate, "chat.create") {
		return
	}
	var req chatRequest
	if !s.decodeJSON(w, r, &req) {
		return
	}
	prompt, maxTokens, ok := s.validateChatRequest(w, r, &req)
	if !ok {
		return
	}
	model, resolveErr := s.resolveModel(r.Context(), req.Model, true)
	if resolveErr != nil {
		writeResolveError(w, r, resolveErr)
		return
	}
	if identity, authenticated := identityFrom(r); authenticated && !s.tenantModelAllowed(identity, model.ID) {
		s.auditEvent(r, "chat.create", model.ID, "denied")
		writeError(w, r, http.StatusForbidden, "permission_error", "tenant_model_denied", "model not available to this tenant")
		return
	}
	idemKey := r.Header.Get("Idempotency-Key")
	if len(idemKey) > 256 {
		writeError(w, r, http.StatusBadRequest, "invalid_request_error", "invalid_idempotency_key", "idempotency key too long")
		return
	}
	sessionID, allowRestart, headerOK := parseSessionHeaders(w, r)
	if !headerOK {
		return
	}
	releaseTenant, tenantOK := s.acquireTenant(w, r, "chat.create", model.ID)
	if !tenantOK {
		return
	}
	defer releaseTenant()
	auditOutcome := "error"
	defer func() { s.auditEvent(r, "chat.create", model.ID, auditOutcome) }()
	done := s.track()
	ctx, cancel := s.requestContext(r)
	defer cancel()

	if req.Stream {
		generate := func(ctx context.Context, emit func(string) error) (Usage, error) {
			if router := s.router.Load(); router != nil {
				res, err := router.Execute(ctx, RouteRequest{
					ModelID: model.ID, Task: TaskChat, Prompt: prompt, MaxTokens: maxTokens,
					Emit: emit, IdempotencyKey: idemKey, SessionID: sessionID, TenantID: requestTenantID(r),
					AllowStreamRestart: allowRestart,
					Quantization:       model.Quantization, Platform: model.Platform,
				})
				return res.Usage, err
			}
			return model.Chat.GenerateStream(ctx, prompt, maxTokens, emit)
		}
		if s.serveChatStream(w, r, ctx, model.ID, maxTokens, generate, done) {
			auditOutcome = "ok"
		}
		return
	}

	var text string
	var usage Usage
	var err error
	if router := s.router.Load(); router != nil {
		var res RouteResult
		res, err = router.Execute(ctx, RouteRequest{
			ModelID: model.ID, Task: TaskChat, Prompt: prompt, MaxTokens: maxTokens,
			IdempotencyKey: idemKey, SessionID: sessionID, TenantID: requestTenantID(r), AllowStreamRestart: allowRestart,
			Quantization: model.Quantization, Platform: model.Platform,
		})
		text, usage = res.Text, res.Usage
	} else {
		text, usage, err = model.Chat.Generate(ctx, prompt, maxTokens)
	}
	if err != nil {
		done(false)
		mapBackendError(w, r, err)
		return
	}
	if int64(len(text)) > s.cfg.MaxResponseBytes {
		done(false)
		writeError(w, r, http.StatusBadGateway, "upstream_error", "upstream_error", "backend response too large")
		return
	}
	done(true)
	auditOutcome = "ok"
	usage = usage.normalized()
	finish := finishReason(usage, maxTokens)
	writeJSON(w, http.StatusOK, map[string]any{
		"id":      "chatcmpl-" + requestID(r),
		"object":  "chat.completion",
		"created": time.Now().Unix(),
		"model":   model.ID,
		"choices": []chatChoice{{
			Index:        0,
			Message:      &chatMessage{Role: "assistant", Content: text},
			FinishReason: &finish,
		}},
		"usage": usage,
	})
}

// --- /v1/embeddings ---

type embeddingsRequest struct {
	Model          string      `json:"model"`
	Input          inputValues `json:"input"`
	Dimensions     *int        `json:"dimensions"`
	EncodingFormat string      `json:"encoding_format"`
	User           string      `json:"user"`
}

type inputValues struct{ values []string }

func (in *inputValues) UnmarshalJSON(data []byte) error {
	if len(data) == 0 || string(data) == "null" {
		return fmt.Errorf("%w: input is required", errs.ErrInvalidArgument)
	}
	var one string
	if err := unmarshalStrict(data, &one); err == nil {
		in.values = []string{one}
		return nil
	}
	var many []string
	if err := unmarshalStrict(data, &many); err != nil {
		return fmt.Errorf("%w: input must be a string or string array", errs.ErrInvalidArgument)
	}
	in.values = many
	return nil
}

func (s *Server) handleEmbeddings(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	if !s.requireScope(w, r, ScopeEmbeddingsCreate, "embeddings.create") {
		return
	}
	var req embeddingsRequest
	if !s.decodeJSON(w, r, &req) {
		return
	}
	fail := func(status int, code, message string) {
		writeError(w, r, status, "invalid_request_error", code, message)
	}
	if req.EncodingFormat != "" && req.EncodingFormat != "float" {
		fail(http.StatusBadRequest, "unsupported_encoding_format", "only float encoding_format is supported")
		return
	}
	if req.Dimensions != nil && *req.Dimensions < 1 {
		fail(http.StatusBadRequest, "invalid_dimensions", "dimensions must be positive")
		return
	}
	inputs := req.Input.values
	if len(inputs) == 0 {
		fail(http.StatusBadRequest, "invalid_input", "input must not be empty")
		return
	}
	if len(inputs) > s.cfg.MaxEmbedInputs {
		fail(http.StatusRequestEntityTooLarge, "request_too_large", "too many embedding inputs")
		return
	}
	for _, in := range inputs {
		if strings.TrimSpace(in) == "" {
			fail(http.StatusBadRequest, "invalid_input", "embedding input must not be empty")
			return
		}
		if len(in) > s.cfg.MaxEmbedInputBytes {
			fail(http.StatusRequestEntityTooLarge, "request_too_large", "embedding input too large")
			return
		}
	}
	model, resolveErr := s.resolveModel(r.Context(), req.Model, false)
	if resolveErr != nil {
		writeResolveError(w, r, resolveErr)
		return
	}
	if identity, authenticated := identityFrom(r); authenticated && !s.tenantModelAllowed(identity, model.ID) {
		s.auditEvent(r, "embeddings.create", model.ID, "denied")
		writeError(w, r, http.StatusForbidden, "permission_error", "tenant_model_denied", "model not available to this tenant")
		return
	}
	idemKey := r.Header.Get("Idempotency-Key")
	if len(idemKey) > 256 {
		fail(http.StatusBadRequest, "invalid_idempotency_key", "idempotency key too long")
		return
	}
	sessionID, _, headerOK := parseSessionHeaders(w, r)
	if !headerOK {
		return
	}
	releaseTenant, tenantOK := s.acquireTenant(w, r, "embeddings.create", model.ID)
	if !tenantOK {
		return
	}
	defer releaseTenant()
	auditOutcome := "error"
	defer func() { s.auditEvent(r, "embeddings.create", model.ID, auditOutcome) }()
	done := s.track()
	ctx, cancel := s.requestContext(r)
	defer cancel()

	var vectors [][]float64
	var err error
	if router := s.router.Load(); router != nil {
		var res RouteResult
		res, err = router.Execute(ctx, RouteRequest{
			ModelID: model.ID, Task: TaskEmbeddings, Inputs: inputs,
			IdempotencyKey: idemKey, SessionID: sessionID, TenantID: requestTenantID(r),
			Quantization: model.Quantization, Platform: model.Platform,
		})
		vectors = res.Vectors
	} else {
		vectors, err = model.Embed.Embed(ctx, inputs)
	}
	if err != nil {
		done(false)
		mapBackendError(w, r, err)
		return
	}
	dim := -1
	valid := len(vectors) == len(inputs) && len(vectors) > 0
	if valid {
		for _, vec := range vectors {
			if len(vec) == 0 || (dim >= 0 && len(vec) != dim) {
				valid = false
				break
			}
			dim = len(vec)
			for _, v := range vec {
				if math.IsNaN(v) || math.IsInf(v, 0) {
					valid = false
					break
				}
			}
			if !valid {
				break
			}
		}
	}
	if !valid {
		done(false)
		writeError(w, r, http.StatusBadGateway, "upstream_error", "upstream_error", "backend returned invalid embeddings")
		return
	}
	if req.Dimensions != nil && *req.Dimensions != dim {
		done(false)
		fail(http.StatusBadRequest, "dimensions_mismatch", "requested dimensions do not match backend output")
		return
	}
	done(true)
	auditOutcome = "ok"
	type embeddingItem struct {
		Object    string    `json:"object"`
		Index     int       `json:"index"`
		Embedding []float64 `json:"embedding"`
	}
	data := make([]embeddingItem, len(vectors))
	for i, vec := range vectors {
		data[i] = embeddingItem{Object: "embedding", Index: i, Embedding: vec}
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data":   data,
		"model":  model.ID,
		"usage":  Usage{}, // backend subset tidak melaporkan token; nol berarti tidak dilaporkan
	})
}
