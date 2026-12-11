package gateway

import (
	"fmt"
	"net/http"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/observability"
)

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
