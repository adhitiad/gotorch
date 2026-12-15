// Server MCP tekstual (JSON-RPC 2.0) untuk dokumentasi GoTorch.
//
// Dua era protokol dilayani terpisah. Era modern 2026-07-28 bersifat
// stateless: setiap request membawa metadata di params._meta, memakai
// server/discover, dan tidak memerlukan initialize. Era legacy 2025-03-26
// dibekukan apa adanya (initialize, ping, tools/list, tools/call) agar klien
// lama tetap bekerja. Rinciannya ada di protocol.go, protocol_modern.go, dan
// protocol_legacy.go.
//
// Transport yang didukung: stdio (offline/local) dan HTTP POST JSON
// (online/remote, lihat http.go). Server ini hanya membaca dokumentasi dari
// katalog lokal; tidak ada akses tulis, jaringan keluar, atau eksekusi kode.
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/observability"
)

const (
	serverName     = "gotorch-docs"
	serverVersion  = "0.1.0"
	maxLineBytes   = 10 << 20
	maxSearchHits  = 50
	maxMethodBytes = 256
)

// Server menangani pesan JSON-RPC MCP di atas katalog dokumentasi.
type Server struct {
	catalog           *Catalog
	runtimePolicy     *RuntimePolicy
	runtimeSource     RuntimeInspectionSource
	runtimeModels     *BoundedInferenceModels
	inferenceLimiter  *inferenceCallerLimiter
	runtimePrincipals []resolvedRuntimePrincipal
	auditLogger       *observability.Logger
	metricsRegistry   *observability.Registry
	runStore          *runtimeRunStore
	auditRing         *boundedAuditRing

	healthCacheMu sync.Mutex
	healthFD      observability.FDInfo
	healthFDAt    time.Time
	healthFDSet   bool
}

// NewServer membuat server MCP dari katalog yang diberikan.
func NewServer(catalog *Catalog) *Server { return &Server{catalog: catalog} }

// NewServerWithRuntimePolicy membuat server MCP dengan alat inspeksi runtime
// (TASK_46 T46.2) terikat pada policy dan sumber yang diberikan. Policy nil
// atau disabled berarti alat runtime tidak diiklankan dan setiap panggilan
// ditolak.
func NewServerWithRuntimePolicy(catalog *Catalog, policy *RuntimePolicy, source RuntimeInspectionSource) *Server {
	return &Server{catalog: catalog, runtimePolicy: policy, runtimeSource: source, metricsRegistry: newRuntimeMetricsRegistry(), runStore: newRuntimeRunStoreForPolicy(policy), auditRing: newBoundedAuditRingForPolicy(policy)}
}

// NewServerWithRuntimeModels membuat server dengan inferensi terbatasi
// (TASK_46 T46.3) terikat pada model yang sudah dimuat operator. Limiter
// admission per-pemanggil dibuat dari policy yang sama.
func NewServerWithRuntimeModels(catalog *Catalog, policy *RuntimePolicy, source RuntimeInspectionSource, models *BoundedInferenceModels) *Server {
	server := &Server{catalog: catalog, runtimePolicy: policy, runtimeSource: source, runtimeModels: models, metricsRegistry: newRuntimeMetricsRegistry(), runStore: newRuntimeRunStoreForPolicy(policy), auditRing: newBoundedAuditRingForPolicy(policy)}
	if policy != nil {
		server.inferenceLimiter = newInferenceCallerLimiter(policy)
	}
	return server
}

// Handle memproses satu pesan JSON-RPC dan mengembalikan body respons.
// (nil, nil) berarti tidak ada respons (notifikasi).
func (s *Server) Handle(ctx context.Context, raw []byte) ([]byte, error) {
	reply, err := s.handleMessage(ctx, raw)
	if err != nil || reply == nil {
		return nil, err
	}
	return reply.body, nil
}

func docToolDefinitions() []map[string]any {
	stringProp := map[string]any{"type": "string"}
	return []map[string]any{
		{
			"name":        "list_packages",
			"description": "List every documented GoTorch package and executable with import path, available documentation languages, doc paths, and status parsed from the English page header. Packages present in src/ or cmd/ without a usage page are included with empty languages. Discovery is live: framework updates appear without restarting the server.",
			"inputSchema": map[string]any{"type": "object", "properties": map[string]any{}},
		},
		{
			"name":        "get_package_docs",
			"description": "Get the full usage documentation Markdown for one package/executable in one language (en, id, jp, zh; default en).",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"name":     stringProp,
					"language": map[string]any{"type": "string", "enum": []string{"en", "id", "jp", "zh"}},
				},
				"required": []string{"name"},
			},
		},
		{
			"name":        "search_docs",
			"description": "Case-insensitive substring search across usage documentation pages of one language (default en). Returns package, line number, and snippet per hit (max 50).",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"query":    stringProp,
					"language": map[string]any{"type": "string", "enum": []string{"en", "id", "jp", "zh"}},
					"limit":    map[string]any{"type": "integer", "minimum": 1, "maximum": maxSearchHits},
				},
				"required": []string{"query"},
			},
		},
		{
			"name":        "list_skills",
			"description": "List repository agent skills (.agents/skills/*/SKILL.md) with name, description, and path.",
			"inputSchema": map[string]any{"type": "object", "properties": map[string]any{}},
		},
		{
			"name":        "get_skill",
			"description": "Get the full SKILL.md content of one repository skill by directory name.",
			"inputSchema": map[string]any{
				"type":       "object",
				"properties": map[string]any{"name": stringProp},
				"required":   []string{"name"},
			},
		},
	}
}

func toolTextResult(text string, isError bool) map[string]any {
	return map[string]any{
		"content": []map[string]any{{"type": "text", "text": text}},
		"isError": isError,
	}
}

// maxToolArgsBytes membatasi ukuran argumen alat agar payload besar tidak
// menumpuk memori per panggilan.
const maxToolArgsBytes = 64 << 10

// getPackageDocsArgs adalah skema argumen get_package_docs yang diketahui;
// field lain ditolak oleh strictUnmarshal.
type getPackageDocsArgs struct {
	Name     string `json:"name"`
	Language string `json:"language,omitempty"`
}

// searchDocsArgs adalah skema argumen search_docs yang diketahui.
type searchDocsArgs struct {
	Query    string `json:"query"`
	Language string `json:"language,omitempty"`
	Limit    int    `json:"limit,omitempty"`
}

// getSkillArgs adalah skema argumen get_skill yang diketahui.
type getSkillArgs struct {
	Name string `json:"name"`
}

// emptyArgs adalah skema argumen kosong untuk list_packages dan list_skills.
type emptyArgs struct{}

func (s *Server) callTool(ctx context.Context, rawParams json.RawMessage) map[string]any {
	if int64(len(rawParams)) > maxToolArgsBytes {
		return toolTextResult("tools/call params exceed size limit", true)
	}
	var params struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
		Meta      json.RawMessage `json:"_meta,omitempty"`
	}
	if err := strictUnmarshal(rawParams, &params); err != nil {
		return toolTextResult("invalid tools/call params: "+err.Error(), true)
	}
	args := params.Arguments
	if len(args) == 0 {
		args = json.RawMessage("{}")
	}
	if int64(len(args)) > maxToolArgsBytes {
		return toolTextResult("tools/call arguments exceed size limit", true)
	}
	switch params.Name {
	case "list_packages":
		var a emptyArgs
		if err := strictUnmarshal(args, &a); err != nil {
			return toolTextResult("invalid arguments: "+err.Error(), true)
		}
		packages, err := s.catalog.Packages()
		if err != nil {
			return toolTextResult(err.Error(), true)
		}
		return toolTextResult(mustJSON(packages), false)
	case "get_package_docs":
		var a getPackageDocsArgs
		if err := strictUnmarshal(args, &a); err != nil {
			return toolTextResult("invalid arguments: "+err.Error(), true)
		}
		if a.Name == "" {
			return toolTextResult("invalid arguments: name is required", true)
		}
		if a.Language != "" && !knownDocLanguage(a.Language) {
			return toolTextResult(fmt.Sprintf("invalid arguments: language %q unsupported (want en, id, jp, zh)", a.Language), true)
		}
		docs, err := s.catalog.PackageDocs(a.Name, a.Language)
		if err != nil {
			return toolTextResult(err.Error(), true)
		}
		return toolTextResult(docs, false)
	case "search_docs":
		var a searchDocsArgs
		if err := strictUnmarshal(args, &a); err != nil {
			return toolTextResult("invalid arguments: "+err.Error(), true)
		}
		if a.Query == "" {
			return toolTextResult("invalid arguments: query is required", true)
		}
		if a.Language != "" && !knownDocLanguage(a.Language) {
			return toolTextResult(fmt.Sprintf("invalid arguments: language %q unsupported (want en, id, jp, zh)", a.Language), true)
		}
		if a.Limit < 1 {
			a.Limit = 1
		}
		if a.Limit > maxSearchHits {
			a.Limit = maxSearchHits
		}
		hits, err := s.catalog.SearchDocs(a.Query, a.Language, a.Limit)
		if err != nil {
			return toolTextResult(err.Error(), true)
		}
		return toolTextResult(mustJSON(hits), false)
	case "list_skills":
		var a emptyArgs
		if err := strictUnmarshal(args, &a); err != nil {
			return toolTextResult("invalid arguments: "+err.Error(), true)
		}
		skills, err := s.catalog.Skills()
		if err != nil {
			return toolTextResult(err.Error(), true)
		}
		return toolTextResult(mustJSON(skills), false)
	case "get_skill":
		var a getSkillArgs
		if err := strictUnmarshal(args, &a); err != nil {
			return toolTextResult("invalid arguments: "+err.Error(), true)
		}
		if a.Name == "" {
			return toolTextResult("invalid arguments: name is required", true)
		}
		docs, err := s.catalog.SkillDocs(a.Name)
		if err != nil {
			return toolTextResult(err.Error(), true)
		}
		return toolTextResult(docs, false)
	case "runtime_status":
		return s.auditedRuntimeCall(ctx, "runtime_status", args, func() map[string]any { return s.callRuntimeStatus(ctx, args) })
	case "list_approved_models":
		return s.auditedRuntimeCall(ctx, "list_approved_models", args, func() map[string]any { return s.callListApprovedModels(ctx, args) })
	case "inspect_approved_model":
		return s.auditedRuntimeCall(ctx, "inspect_approved_model", args, func() map[string]any { return s.callInspectApprovedModel(ctx, args) })
	case "list_available_backends":
		return s.auditedRuntimeCall(ctx, "list_available_backends", args, func() map[string]any { return s.callListAvailableBackends(ctx, args) })
	case "run_bounded_inference":
		return s.auditedRuntimeCall(ctx, "run_bounded_inference", args, func() map[string]any { return s.callRunBoundedInference(ctx, args) })
	case "get_runtime_health":
		return s.auditedRuntimeCall(ctx, "get_runtime_health", args, func() map[string]any { return s.callGetRuntimeHealth(ctx, args) })
	case "get_runtime_metrics":
		return s.auditedRuntimeCall(ctx, "get_runtime_metrics", args, func() map[string]any { return s.callGetRuntimeMetrics(ctx, args) })
	case "get_inference_run_summary":
		return s.auditedRuntimeCall(ctx, "get_inference_run_summary", args, func() map[string]any { return s.callGetInferenceRunSummary(ctx, args) })
	case "list_runtime_events":
		return s.auditedRuntimeCall(ctx, "list_runtime_events", args, func() map[string]any { return s.callListRuntimeEvents(ctx, args) })
	case "get_slo_summary":
		return s.auditedRuntimeCall(ctx, "get_slo_summary", args, func() map[string]any { return s.callGetSLOSummary(ctx, args) })
	default:
		return toolTextResult(fmt.Sprintf("unknown tool %q", params.Name), true)
	}
}

func mustJSON(value any) string {
	data, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		return fmt.Sprintf("%v", value)
	}
	return string(data)
}

// ServeStdio menjalankan loop protokol dari stdin ke stdout. Stdout hanya
// berisi pesan JSON-RPC; semua diagnostik ditulis ke stderr oleh pemanggil.
func (s *Server) ServeStdio(ctx context.Context, in io.Reader, out io.Writer) error {
	scanner := bufio.NewScanner(in)
	scanner.Buffer(make([]byte, 64<<10), maxLineBytes)
	writer := bufio.NewWriter(out)
	defer writer.Flush()
	for scanner.Scan() {
		line := scanner.Bytes()
		if len(line) == 0 {
			continue
		}
		resp, handleErr := s.Handle(ctx, line)
		if handleErr != nil || resp == nil {
			continue
		}
		if _, err := writer.Write(resp); err != nil {
			return err
		}
		if err := writer.WriteByte('\n'); err != nil {
			return err
		}
		if err := writer.Flush(); err != nil {
			return err
		}
	}
	return scanner.Err()
}
