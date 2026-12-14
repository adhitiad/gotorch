// Package main — runtime_audit.go memancarkan event audit terbatasi dan
// teredaksi untuk setiap panggilan alat runtime MCP (TASK_46 T46.4) memakai
// kontrak observabilitas TASK_21 (observability.LogRecord + Logger yang
// selalu meredaksi). Record hanya berisi metadata: tool, principal terverifikasi,
// keputusan, kategori alasan stabil, alias allowlist (bila berlaku), korelasi
// model/revisi, durasi, dan jumlah token. Prompt, completion, kredensial,
// header, dan jalur berkas tidak pernah disertakan.
package main

import (
	"context"
	"encoding/json"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/observability"
)

const (
	// Component memakai '-' karena validComponent TASK_21 hanya mengizinkan
	// huruf kecil, digit, '_' dan '-' (titik ditolak dan record dibuang).
	auditComponent = "gotorch-mcp-runtime"
	auditMessage   = "runtime_tool.audit"
)

// SetRuntimeAuditLogger memasang logger audit TASK_21 pada server. Nil
// berarti audit nonaktif (no-op); alat runtime tetap berfungsi.
func (s *Server) SetRuntimeAuditLogger(logger *observability.Logger) {
	if s == nil {
		return
	}
	s.auditLogger = logger
}

// auditedRuntimeCall menjalankan satu handler alat runtime dan mencatat
// tepat satu event audit metadata setelahnya. Kegagalan audit tidak pernah
// mengubah hasil panggilan.
func (s *Server) auditedRuntimeCall(ctx context.Context, tool string, rawArgs json.RawMessage, fn func() map[string]any) map[string]any {
	started := time.Now()
	result := fn()
	duration := time.Since(started)
	s.recordRuntimeToolMetrics(tool, result, duration)
	s.emitRuntimeAudit(ctx, tool, rawArgs, result, duration)
	return result
}

func (s *Server) emitRuntimeAudit(ctx context.Context, tool string, rawArgs json.RawMessage, result map[string]any, duration time.Duration) {
	if s == nil || s.auditLogger == nil {
		return
	}
	text, isError := toolResultParts(result)
	phase, category, level, reason, decision := classifyRuntimeAudit(text, isError)
	fields := map[string]any{
		"tool":     tool,
		"decision": decision,
		"reason":   reason,
	}
	if caller, ok := runtimeCallerFromContext(ctx); ok && caller.Principal != "" {
		fields["principal"] = boundRuntimeString(caller.Principal, maxRuntimeNameBytes)
	}
	correlation := observability.Correlation{}
	if alias := auditAlias(s, rawArgs); alias != "" {
		fields["alias"] = alias
		if s.runtimePolicy != nil {
			if entry, ok := s.runtimePolicy.ModelAliasFor(alias); ok {
				correlation.ModelID = entry.ModelName
				correlation.ModelRevision = entry.Revision
			}
		}
	}
	if tool == "run_bounded_inference" && !isError {
		var inferenceResult boundedInferenceResult
		if err := json.Unmarshal([]byte(text), &inferenceResult); err == nil {
			fields["tokens_generated"] = inferenceResult.TokensGenerated
		}
	}
	record := observability.LogRecord{
		Time:          time.Now().UTC(),
		Level:         level,
		Message:       auditMessage,
		Component:     auditComponent,
		Stage:         observability.StageToolExecution,
		Phase:         phase,
		Correlation:   correlation,
		ErrorCategory: category,
		DurationMS:    duration.Milliseconds(),
		Fields:        fields,
	}
	s.auditLogger.Log(record)
}

// toolResultParts mengekstrak teks dan flag error dari hasil toolTextResult
// tanpa mengasumsikan bentuk yang lebih dari kontrak internal server.
func toolResultParts(result map[string]any) (string, bool) {
	isError, _ := result["isError"].(bool)
	content, ok := result["content"].([]map[string]any)
	if !ok || len(content) == 0 {
		return "", isError
	}
	text, _ := content[0]["text"].(string)
	return text, isError
}

// classifyRuntimeAudit memetakan hasil handler ke fase/kategori/level TASK_21
// dan kategori alasan audit stabil.
func classifyRuntimeAudit(text string, isError bool) (observability.Phase, observability.ErrorCategory, observability.Level, string, string) {
	if !isError {
		return observability.PhaseFinish, observability.ErrorCategoryNone, observability.LevelInfo, "success", "allowed"
	}
	phase := observability.PhaseError
	category := observability.ErrorCategoryInternal
	reason := "error"
	switch {
	case text == runtimeToolDeniedMessage:
		category = observability.ErrorCategoryUnauthorized
		reason = "unauthorized"
	case strings.Contains(text, "admission denied"):
		category = observability.ErrorCategoryResourceExhausted
		reason = "admission_denied"
	case strings.Contains(text, "timed out"):
		category = observability.ErrorCategoryDeadlineExceeded
		reason = "timeout"
	case strings.Contains(text, "cancelled"):
		phase = observability.PhaseCancelled
		category = observability.ErrorCategoryCancelled
		reason = "cancelled"
	case strings.Contains(text, "busy"):
		category = observability.ErrorCategoryResourceExhausted
		reason = "busy"
	case strings.Contains(text, "result exceeds size limit"):
		category = observability.ErrorCategoryResourceExhausted
		reason = "result_too_large"
	case strings.Contains(text, "invalid arguments"):
		category = observability.ErrorCategoryInvalidArgument
		reason = "invalid_arguments"
	}
	return phase, category, observability.LevelForOutcome(phase, category), reason, "denied"
}

// auditAlias mengekstrak alias dari argumen hanya bila alias tersebut valid
// secara slug dan terdaftar pada allowlist operator. Alias tak dikenal atau
// tidak valid tidak pernah dicatat (tidak ada sampah kendali pemanggil di
// log operator).
func auditAlias(server *Server, rawArgs json.RawMessage) string {
	if server == nil || server.runtimePolicy == nil {
		return ""
	}
	var args struct {
		Alias string `json:"alias,omitempty"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return ""
	}
	if args.Alias == "" || len(args.Alias) > MaxAliasBytes || !isValidAliasSlug(args.Alias) {
		return ""
	}
	if _, ok := server.runtimePolicy.ModelAliasFor(args.Alias); !ok {
		return ""
	}
	return args.Alias
}
