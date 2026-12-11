package gateway

import (
	"fmt"
	"math"
	"net/http"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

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
