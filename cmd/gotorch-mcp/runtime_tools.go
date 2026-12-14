// Package main — runtime_tools.go mengimplementasikan alat inspeksi runtime
// MCP read-only (TASK_46 T46.2): runtime_status, list_approved_models,
// inspect_approved_model, dan list_available_backends. Alat ini hanya tersedia
// bila operator mengaktifkan runtime tools dengan konfigurasi yang lolos
// validasi (runtime_policy.go). Pemeriksaan otorisasi berjalan pada setiap
// panggilan; skema alat, anotasi, atau keberuntungan nama alias bukan batas
// otorisasi. run_bounded_inference secara sengaja belum diimplementasikan
// (gerbang opsional T46.3) dan get_inference_result dihapus dari cakupan oleh
// audit T46.0.
package main

import (
	"context"
	"encoding/json"
	"strings"
)

// runtimeToolDeniedMessage dipakai secara identik untuk pemanggil tidak
// terautentikasi, tidak terotorisasi, alias tidak dikenal, dan alias yang
// tidak ada dalam allowlist. Pesan yang sama mencegah oracle keberadaan alias
// terlindungi.
const runtimeToolDeniedMessage = "request denied"

// RuntimeCaller adalah prinsipal pemanggil terverifikasi yang disebarkan
// transport (TASK_45/T46.4) melalui context. Header yang dikirim caller
// sendiri tidak pernah dipercaya untuk mengisi nilai ini.
type RuntimeCaller struct {
	Principal     string
	Roles         []string
	Authenticated bool
}

type runtimeCallerContextKey struct{}

// withRuntimeCaller menyematkan prinsipal pemanggil terverifikasi ke context.
func withRuntimeCaller(ctx context.Context, caller RuntimeCaller) context.Context {
	return context.WithValue(ctx, runtimeCallerContextKey{}, caller)
}

func runtimeCallerFromContext(ctx context.Context) (RuntimeCaller, bool) {
	if ctx == nil {
		return RuntimeCaller{}, false
	}
	caller, ok := ctx.Value(runtimeCallerContextKey{}).(RuntimeCaller)
	return caller, ok
}

// inspectApprovedModelArgs adalah skema argumen inspect_approved_model.
type inspectApprovedModelArgs struct {
	Alias string `json:"alias,omitempty"`
}

// runtimeToolDefinitions adalah definisi alat inspeksi (T46.2). Deskripsi
// menyatakan perilaku read-only dan batas bukti secara eksplisit.
func runtimeToolDefinitions() []map[string]any {
	stringProp := map[string]any{"type": "string"}
	return []map[string]any{
		{
			"name":        "runtime_status",
			"description": "Report bounded runtime inspection status (disabled, unavailable, degraded, or ready) and counts of approved models and backends. Read-only; never reports inference availability on this surface and never exposes secrets, environment, or filesystem paths.",
			"inputSchema": map[string]any{"type": "object", "properties": map[string]any{}, "additionalProperties": false},
		},
		{
			"name":        "list_approved_models",
			"description": "List operator-approved model aliases and immutable revisions in stable alias order. Read-only; models outside the operator allowlist are omitted and no paths or URLs are returned.",
			"inputSchema": map[string]any{"type": "object", "properties": map[string]any{}, "additionalProperties": false},
		},
		{
			"name":        "inspect_approved_model",
			"description": "Inspect one allowlisted model alias: architecture, dtype, artifact format, quantization, tokenizer, revision, evidence level, and fallback reason. Read-only; execution support is never inferred from metadata or adapter registration.",
			"inputSchema": map[string]any{
				"type":                 "object",
				"properties":           map[string]any{"alias": stringProp},
				"required":             []string{"alias"},
				"additionalProperties": false,
			},
		},
		{
			"name":        "list_available_backends",
			"description": "List registered artifact adapter/backends with adapter status, evidence level, and fallback reason. Read-only; a registered adapter is not claimed as executable model support.",
			"inputSchema": map[string]any{"type": "object", "properties": map[string]any{}, "additionalProperties": false},
		},
	}
}

// toolDefinitions mengembalikan definisi alat dokumentasi, ditambah alat
// inspeksi runtime bila operator telah mengaktifkannya. Pada jalur legacy
// definisi runtime tidak pernah diiklankan (lihat docToolDefinitions).
func (s *Server) toolDefinitions() []map[string]any {
	definitions := docToolDefinitions()
	if s != nil && s.runtimePolicy != nil && s.runtimePolicy.Enabled() {
		definitions = append(definitions, runtimeToolDefinitions()...)
		definitions = append(definitions, s.observabilityToolDefinitions()...)
		if s.runtimeModels != nil && s.runtimeModels.Len() > 0 {
			definitions = append(definitions, boundedInferenceToolDefinition())
		}
	}
	return definitions
}

// runtimeAllowed menegakkan default-deny: policy harus enabled, pemanggil
// harus terautentikasi, dan role pemanggil harus diizinkan untuk alat.
func (s *Server) runtimeAllowed(ctx context.Context, tool string) bool {
	if s == nil || s.runtimePolicy == nil || !s.runtimePolicy.Enabled() {
		return false
	}
	caller, ok := runtimeCallerFromContext(ctx)
	if !ok || !caller.Authenticated {
		return false
	}
	return s.runtimePolicy.ToolAllowed(tool, caller.Roles)
}

func runtimeDeniedResult() map[string]any {
	return toolTextResult(runtimeToolDeniedMessage, true)
}

// runtimeJSONResult membatasi ukuran respons alat runtime; respons yang
// melampaui batas ditolak secara keseluruhan, tidak pernah dipotong senyap.
func runtimeJSONResult(value any) map[string]any {
	text := mustJSON(value)
	if len(text) > maxRuntimeOutputBytes {
		return toolTextResult("result exceeds size limit", true)
	}
	return toolTextResult(text, false)
}

func (s *Server) callRuntimeStatus(ctx context.Context, rawArgs json.RawMessage) map[string]any {
	var args emptyArgs
	if err := strictUnmarshal(rawArgs, &args); err != nil {
		return toolTextResult("invalid arguments: "+err.Error(), true)
	}
	if !s.runtimeAllowed(ctx, "runtime_status") {
		return runtimeDeniedResult()
	}
	if s.runtimeSource == nil {
		return runtimeJSONResult(RuntimeStatusInfo{
			State:              runtimeStateUnavailable,
			PolicyEnabled:      true,
			DefaultDeny:        true,
			InferenceAvailable: false,
			FallbackReason:     "no runtime inspection source bound in this process",
		})
	}
	return runtimeJSONResult(s.runtimeSource.Status())
}

func (s *Server) callListApprovedModels(ctx context.Context, rawArgs json.RawMessage) map[string]any {
	var args emptyArgs
	if err := strictUnmarshal(rawArgs, &args); err != nil {
		return toolTextResult("invalid arguments: "+err.Error(), true)
	}
	if !s.runtimeAllowed(ctx, "list_approved_models") {
		return runtimeDeniedResult()
	}
	if s.runtimeSource == nil {
		return runtimeJSONResult([]ApprovedModelInfo{})
	}
	models := s.runtimeSource.ApprovedModels()
	if len(models) > maxListedModels {
		models = models[:maxListedModels]
	}
	if models == nil {
		models = []ApprovedModelInfo{}
	}
	return runtimeJSONResult(models)
}

func (s *Server) callInspectApprovedModel(ctx context.Context, rawArgs json.RawMessage) map[string]any {
	var args inspectApprovedModelArgs
	if err := strictUnmarshal(rawArgs, &args); err != nil {
		return toolTextResult("invalid arguments: "+err.Error(), true)
	}
	if !s.runtimeAllowed(ctx, "inspect_approved_model") {
		return runtimeDeniedResult()
	}
	// Penolakan alias sama persis untuk sintaks tidak valid, alias tidak
	// dikenal, dan alias di luar allowlist: tidak ada oracle keberadaan.
	alias := args.Alias
	if alias == "" || len(alias) > MaxAliasBytes || !isValidAliasSlug(alias) ||
		strings.Contains(alias, "/") || strings.Contains(alias, "\\") ||
		strings.Contains(alias, "..") || strings.Contains(alias, "://") {
		return runtimeDeniedResult()
	}
	if _, ok := s.runtimePolicy.ModelAliasFor(alias); !ok {
		return runtimeDeniedResult()
	}
	if s.runtimeSource == nil {
		return runtimeDeniedResult()
	}
	info, ok := s.runtimeSource.ApprovedModel(alias)
	if !ok {
		return runtimeDeniedResult()
	}
	return runtimeJSONResult(info)
}

func (s *Server) callListAvailableBackends(ctx context.Context, rawArgs json.RawMessage) map[string]any {
	var args emptyArgs
	if err := strictUnmarshal(rawArgs, &args); err != nil {
		return toolTextResult("invalid arguments: "+err.Error(), true)
	}
	if !s.runtimeAllowed(ctx, "list_available_backends") {
		return runtimeDeniedResult()
	}
	if s.runtimeSource == nil {
		return runtimeJSONResult([]BackendInfo{})
	}
	backends := s.runtimeSource.Backends()
	if len(backends) > maxListedBackends {
		backends = backends[:maxListedBackends]
	}
	if backends == nil {
		backends = []BackendInfo{}
	}
	return runtimeJSONResult(backends)
}
