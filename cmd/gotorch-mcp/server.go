// Server MCP tekstual (JSON-RPC 2.0) untuk dokumentasi GoTorch.
//
// Protokol yang diimplementasikan adalah subset MCP yang dibutuhkan
// klien agent mana pun: initialize, ping, tools/list, tools/call, dan
// notifications. Transport yang didukung: stdio (offline/local) dan
// HTTP POST JSON (online/remote, lihat http.go). Server ini hanya
// membaca dokumentasi dari katalog lokal; tidak ada akses tulis,
// jaringan keluar, atau eksekusi kode.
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

// emptyArgs adalah argumen kosong untuk panggilan alat MCP tanpa parameter.
type emptyArgs struct{}

const (
	serverName      = "gotorch-docs"
	serverVersion   = "0.1.0"
	defaultProtocol = "2025-03-26"
	maxLineBytes    = 10 << 20
	maxSearchHits   = 50
	maxMethodBytes  = 128
)

// Server menangani pesan JSON-RPC MCP di atas katalog dokumentasi.
type Server struct {
	catalog           *Catalog
	metricsRegistry   *observability.Registry
	runtimePolicy     *RuntimePolicy
	runtimeModels     *BoundedInferenceModels
	healthCacheMu     sync.Mutex
	handleMu          sync.Mutex
	healthFDSet       bool
	healthFDAt        time.Time
	healthFD          observability.FDInfo
	auditLogger       *observability.Logger
	runtimePrincipals []resolvedRuntimePrincipal
	inferenceLimiter  *inferenceCallerLimiter
	runtimeSource     RuntimeInspectionSource
	auditRing         *boundedAuditRing
	runStore          *runtimeRunStore
}

// docToolDefinitions mengembalikan definisi alat dokumentasi MCP.
func docToolDefinitions() []map[string]any {
	return toolDefinitions()
}

// NewServer membuat server MCP dari katalog yang diberikan.
func NewServer(catalog *Catalog) *Server { return &Server{catalog: catalog} }

// NewServerWithRuntimePolicy membuat server MCP dengan kebijakan runtime dan
// sumber inspeksi runtime (digunakan oleh alat observabilitas TASK_47).
func NewServerWithRuntimePolicy(catalog *Catalog, policy *RuntimePolicy, source RuntimeInspectionSource) *Server {
	return &Server{
		catalog:       catalog,
		runtimePolicy: policy,
		runtimeSource: source,
	}
}

// NewServerWithRuntimeModels membuat server MCP dengan kebijakan runtime,
// sumber inspeksi, dan model inferensi terbatasi.
func NewServerWithRuntimeModels(catalog *Catalog, policy *RuntimePolicy, source RuntimeInspectionSource, models *BoundedInferenceModels) *Server {
	return &Server{
		catalog:       catalog,
		runtimePolicy: policy,
		runtimeSource: source,
		runtimeModels: models,
	}
}

func (s *Server) respond(id json.RawMessage, result any) []byte {
	if len(id) == 0 {
		id = json.RawMessage("null")
	}
	data, _ := json.Marshal(rpcResponse{JSONRPC: "2.0", ID: id, Result: result})
	return data
}

func (s *Server) fail(id json.RawMessage, code int, message string) []byte {
	if len(id) == 0 {
		id = json.RawMessage("null")
	}
	data, _ := json.Marshal(rpcResponse{
		JSONRPC: "2.0", ID: id,
		Error: &rpcError{Code: code, Message: message},
	})
	return data
}

// Handle memproses satu pesan JSON-RPC. Mengembalikan (nil, nil) untuk
// notifikasi (tanpa id) yang tidak memerlukan respons.
//
// Handle mendelegasikan semua pemanggilan ke handleMessage/dispatch (era
// modern dan legacy yang terdefinisi di protocol.go), sehingga resources/read,
// prompts/get, resources/list, prompts/list, dan method-method lainnya
// dilayani secara konsisten oleh satu jalur dispatch, bukan oleh switch tua
// di sini yang hanya mencakup tools.
func (s *Server) Handle(ctx context.Context, raw []byte) ([]byte, error) {
	s.handleMu.Lock()
	defer s.handleMu.Unlock()
	reply, err := s.handleMessage(ctx, raw)
	if err != nil {
		return nil, err
	}
	if reply == nil {
		return nil, nil
	}
	return reply.body, nil
}

func toolDefinitions() []map[string]any {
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

func (s *Server) callTool(ctx context.Context, rawParams json.RawMessage) map[string]any {
	var params struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	if err := json.Unmarshal(rawParams, &params); err != nil {
		return toolTextResult("invalid tools/call params: "+err.Error(), true)
	}
	args := params.Arguments
	if len(args) == 0 {
		args = json.RawMessage("{}")
	}
	switch params.Name {
	case "list_packages":
		packages, err := s.catalog.Packages()
		if err != nil {
			return toolTextResult(err.Error(), true)
		}
		return toolTextResult(mustJSON(packages), false)
	case "get_package_docs":
		var a struct {
			Name     string `json:"name"`
			Language string `json:"language"`
		}
		if err := json.Unmarshal(args, &a); err != nil {
			return toolTextResult("invalid arguments: "+err.Error(), true)
		}
		docs, err := s.catalog.PackageDocs(a.Name, a.Language)
		if err != nil {
			return toolTextResult(err.Error(), true)
		}
		return toolTextResult(docs, false)
	case "search_docs":
		var a struct {
			Query    string `json:"query"`
			Language string `json:"language"`
			Limit    int    `json:"limit"`
		}
		if err := json.Unmarshal(args, &a); err != nil {
			return toolTextResult("invalid arguments: "+err.Error(), true)
		}
		hits, err := s.catalog.SearchDocs(a.Query, a.Language, a.Limit)
		if err != nil {
			return toolTextResult(err.Error(), true)
		}
		return toolTextResult(mustJSON(hits), false)
	case "list_skills":
		skills, err := s.catalog.Skills()
		if err != nil {
			return toolTextResult(err.Error(), true)
		}
		return toolTextResult(mustJSON(skills), false)
	case "get_skill":
		var a struct {
			Name string `json:"name"`
		}
		if err := json.Unmarshal(args, &a); err != nil {
			return toolTextResult("invalid arguments: "+err.Error(), true)
		}
		docs, err := s.catalog.SkillDocs(a.Name)
		if err != nil {
			return toolTextResult(err.Error(), true)
		}
		return toolTextResult(docs, false)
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
