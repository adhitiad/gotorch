package main

import (
	"context"
	"encoding/json"
	"net/http"
	"path/filepath"
)

const modernInstructions = "Read-only GoTorch documentation: list_packages, get_package_docs, search_docs, list_skills, get_skill (tools); approved usage docs as resources; curated prompts package-orientation, contributor-onboarding, reproducible-benchmark-planning. Every request carries protocol metadata in _meta; no initialization handshake or session is required."

// handleModern melayani request 2026-07-28 tanpa handshake dan tanpa state.
// Hanya method yang benar-benar diimplementasikan yang dilayani; capabilities
// di server/discover tidak boleh menyebut fitur yang belum ada.
func (s *Server) handleModern(ctx context.Context, req *rpcRequest) *rpcReply {
	switch req.method {
	case "server/discover":
		return newResultReply(req.id, s.discoverResult())
	case "tools/list":
		return newResultReply(req.id, cacheableResult(map[string]any{"tools": s.toolDefinitions()}))
	case "tools/call":
		return newResultReply(req.id, completeResult(s.callTool(ctx, req.params)))
	case "resources/list":
		return newResultReply(req.id, cacheableResult(s.resourcesList()))
	case "resources/read":
		return newResultReply(req.id, completeResult(s.resourcesRead(req.params)))
	case "prompts/list":
		return newResultReply(req.id, cacheableResult(map[string]any{"prompts": promptsList()}))
	case "prompts/get":
		return newResultReply(req.id, completeResult(s.promptsGet(req.params)))
	default:
		// Termasuk ping, initialize, logging/setLevel dan notifications/roots
		// yang dihapus pada revisi ini.
		return newErrorReply(req.id, codeMethodNotFound, "method not found: "+req.method, nil, http.StatusNotFound)
	}
}

func (s *Server) discoverResult() map[string]any {
	return cacheableResult(map[string]any{
		"supportedVersions": append([]string(nil), supportedProtocolVersions...),
		"capabilities": map[string]any{
			"tools": map[string]any{},
			"resources": map[string]any{
				"listChanged": false,
			},
			"prompts": map[string]any{
				"listChanged": false,
			},
		},
		"instructions": s.modernInstructions(),
	})
}

// modernInstructions mengembalikan teks instruksi discover. Bila operator
// mengaktifkan alat runtime, teks menyebutkannya secara eksplisit agar
// klien tidak salah mengira permukaan yang tersedia (dan sebaliknya tidak
// pernah mengiklankan alat yang nonaktif).
func (s *Server) modernInstructions() string {
	if s != nil && s.runtimePolicy != nil && s.runtimePolicy.Enabled() {
		return modernInstructions + " Bounded runtime inspection and inference tools are available to authorized principals only when operator-enabled (disabled by default)."
	}
	return modernInstructions
}

// resourcesList mengembalikan daftar sumber daya yang tersedia dengan petunjuk
// cache. Katalog dibaca langsung dari filesystem pada setiap panggilan.
func (s *Server) resourcesList() map[string]any {
	resources, err := resourceCatalog(s.catalog)
	if err != nil {
		return map[string]any{"resources": []any{}}
	}
	list := make([]map[string]any, 0, len(resources))
	for _, r := range resources {
		list = append(list, map[string]any{
			"uri":         r.URI,
			"name":        r.Name,
			"description": r.Description,
			"mimeType":    r.MIMEType,
			"size":        r.Size,
		})
	}
	return map[string]any{"resources": list}
}

// resourcesRead mengembalikan isi satu sumber daya. URI harus berada di bawah
// root yang disetujui dan melewati validasi traversal/simbolik.
func (s *Server) resourcesRead(rawParams json.RawMessage) map[string]any {
	var params struct {
		URI string `json:"uri"`
	}
	if err := json.Unmarshal(rawParams, &params); err != nil {
		return map[string]any{"isError": true, "content": []map[string]any{{
			"type": "text", "text": "invalid resources/read params: " + err.Error(),
		}}}
	}
	root, rel, err := parseResourceURI(params.URI)
	if err != nil {
		return map[string]any{"isError": true, "content": []map[string]any{{
			"type": "text", "text": "invalid resource URI: " + err.Error(),
		}}}
	}
	data, err := readBoundedResourceFile(filepath.Join(s.catalog.Root, root), rel)
	if err != nil {
		return map[string]any{"isError": true, "content": []map[string]any{{
			"type": "text", "text": "resource read failed: " + err.Error(),
		}}}
	}
	uri := resourceScheme + "://" + root + "/" + filepath.ToSlash(filepath.Clean(rel))
	return map[string]any{
		"contents": []map[string]any{{
			"uri":      uri,
			"mimeType": resourceMIME(rel),
			"text":     string(data),
		}},
	}
}

// promptsGet merender satu prompt kuration dengan argumen yang diberikan.
// Prompt yang tidak dikenal atau argumen wajib yang hilang menghasilkan hasil
// error.
func (s *Server) promptsGet(rawParams json.RawMessage) map[string]any {
	return promptsGet(rawParams)
}

// completeResult menambahkan field wajib hasil modern. Server hanya
// mengembalikan hasil final, sehingga resultType selalu "complete".
func completeResult(result map[string]any) map[string]any {
	result["resultType"] = "complete"
	result["_meta"] = serverInfoMeta()
	return result
}

// cacheableResult menambahkan petunjuk cache. Katalog dibaca langsung dari
// filesystem pada setiap panggilan, jadi ttlMs=0 adalah nilai yang jujur.
func cacheableResult(result map[string]any) map[string]any {
	result = completeResult(result)
	result["ttlMs"] = 0
	result["cacheScope"] = "public"
	return result
}

func serverInfoMeta() map[string]any {
	return map[string]any{metaServerInfoKey: serverInfo()}
}

func serverInfo() map[string]any {
	return map[string]any{"name": serverName, "version": serverVersion}
}
