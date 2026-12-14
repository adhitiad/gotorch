package main

import (
	"context"
	"encoding/json"
	"net/http"
)

const legacyInstructions = "Read-only GoTorch documentation: list_packages, get_package_docs, search_docs, list_skills, get_skill."

// handleLegacy melayani klien initialize 2025-03-26. Jalur ini dibekukan:
// hanya method yang ada di revisi tersebut yang dilayani, dan hasilnya tidak
// memakai field modern seperti resultType, ttlMs, atau _meta.
func (s *Server) handleLegacy(ctx context.Context, req *rpcRequest) *rpcReply {
	switch req.method {
	case "initialize":
		return legacyInitialize(req)
	case "ping":
		return newResultReply(req.id, map[string]any{})
	case "tools/list":
		return newResultReply(req.id, map[string]any{"tools": docToolDefinitions()})
	case "tools/call":
		return newResultReply(req.id, s.callTool(ctx, req.params))
	default:
		// Transport HTTP memetakan method tak dikenal ke 404 seperti jalur
		// modern; status ini juga dipakai unit test protokol.
		return newErrorReply(req.id, codeMethodNotFound, "method not found: "+req.method, nil, http.StatusNotFound)
	}
}

func legacyInitialize(req *rpcRequest) *rpcReply {
	if len(req.params) == 0 {
		return newErrorReply(req.id, codeInvalidParams, "invalid params: initialize requires params.protocolVersion", nil, http.StatusBadRequest)
	}
	var params struct {
		ProtocolVersion string `json:"protocolVersion"`
	}
	if err := json.Unmarshal(req.params, &params); err != nil {
		return newErrorReply(req.id, codeInvalidParams, "invalid params: "+err.Error(), nil, http.StatusBadRequest)
	}
	if params.ProtocolVersion == "" {
		return newErrorReply(req.id, codeInvalidParams, "invalid params: protocolVersion must be a non-empty string", nil, http.StatusBadRequest)
	}
	// Hanya 2025-03-26 yang didukung. Klien yang meminta versi lain
	// dinegosiasikan turun ke versi ini, bukan diberi echo versi yang tidak
	// diimplementasikan.
	return newResultReply(req.id, map[string]any{
		"protocolVersion": legacyProtocol,
		"capabilities":    map[string]any{"tools": map[string]any{"listChanged": false}},
		"serverInfo":      serverInfo(),
		"instructions":    legacyInstructions,
	})
}
