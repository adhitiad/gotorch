package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"unicode/utf8"
)

// Versi protokol. Server melayani dua era secara terpisah: jalur modern
// memakai metadata per-request tanpa handshake, jalur legacy dibekukan pada
// revisi initialize yang sudah ada.
const (
	modernProtocol = "2026-07-28"
	legacyProtocol = "2025-03-26"
)

// supportedProtocolVersions diurutkan dari yang paling diutamakan. Versi
// legacy ikut dicantumkan karena initialize 2025-03-26 benar-benar dilayani;
// discover dan UnsupportedProtocolVersionError tidak boleh menyembunyikannya.
var supportedProtocolVersions = []string{modernProtocol, legacyProtocol}

const (
	metaPrefix                = "io.modelcontextprotocol/"
	metaProtocolVersionKey    = metaPrefix + "protocolVersion"
	metaClientInfoKey         = metaPrefix + "clientInfo"
	metaClientCapabilitiesKey = metaPrefix + "clientCapabilities"
	metaServerInfoKey         = metaPrefix + "serverInfo"
)

// Kode error JSON-RPC/MCP yang dipakai server.
const (
	codeParseError         = -32700
	codeInvalidRequest     = -32600
	codeMethodNotFound     = -32601
	codeInvalidParams      = -32602
	codeInternalError      = -32603
	codeHeaderMismatch     = -32020
	codeUnsupportedVersion = -32022
)

// rpcRequest adalah envelope yang sudah tervalidasi. Field transport (version,
// name) diisi dari _meta dan params agar handler HTTP dapat mencocokkannya
// dengan header tanpa mem-parse ulang body.
type rpcRequest struct {
	ID      json.RawMessage `json:"id"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
	modern  bool
	version string
	name    string
	hasName bool
}

type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
	Data    any    `json:"data,omitempty"`
}

type rpcResponse struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id"`
	Result  any             `json:"result,omitempty"`
	Error   *rpcError       `json:"error,omitempty"`
}

// rpcReply membawa body JSON-RPC dan status HTTP yang sesuai. Transport stdio
// hanya memakai body; transport HTTP memakai keduanya.
type rpcReply struct {
	body   []byte
	status int
}

// handleMessage memvalidasi envelope JSON-RPC lalu memilih era protokol.
// Era modern dipilih hanya bila params._meta memuat field milik MCP
// (io.modelcontextprotocol/*); tanpa itu request dilayani sebagai legacy agar
// klien lama tetap bekerja. Tidak ada state sesi di jalur mana pun.
func (s *Server) handleMessage(ctx context.Context, raw []byte) (*rpcReply, error) {
	req, reply := parseEnvelope(raw)
	if reply != nil {
		return reply, nil
	}
	if req == nil {
		return nil, nil // notifikasi tidak dibalas
	}
	return s.dispatch(ctx, req), nil
}

// dispatch meneruskan request yang sudah tervalidasi ke era yang sesuai.
func (s *Server) dispatch(ctx context.Context, req *rpcRequest) *rpcReply {
	if req.modern {
		return s.handleModern(ctx, req)
	}
	return s.handleLegacy(ctx, req)
}

// parseEnvelope memvalidasi struktur JSON-RPC dan _meta. Hasil (nil, nil)
// berarti pesan tersebut notifikasi. Error dikembalikan sebagai reply siap
// kirim agar stdio dan HTTP memakai klasifikasi yang sama.
func parseEnvelope(raw []byte) (*rpcRequest, *rpcReply) {
	raw = bytes.TrimPrefix(raw, []byte{0xEF, 0xBB, 0xBF}) // toleransi BOM UTF-8
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || !utf8.Valid(trimmed) || !json.Valid(trimmed) {
		return nil, newErrorReply(nil, codeParseError, "parse error: invalid JSON", nil, http.StatusBadRequest)
	}
	if trimmed[0] != '{' {
		return nil, newErrorReply(nil, codeInvalidRequest, "invalid request: expected a JSON object", nil, http.StatusBadRequest)
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(trimmed, &fields); err != nil {
		return nil, newErrorReply(nil, codeInvalidRequest, "invalid request: "+err.Error(), nil, http.StatusBadRequest)
	}

	idRaw, hasID := fields["id"]
	if !hasID {
		if _, hasMethod := fields["method"]; !hasMethod {
			// Body tanpa id dan tanpa method bukan notifikasi; klien tidak
			// boleh mengirim respons JSON-RPC ke server.
			return nil, newErrorReply(nil, codeInvalidRequest, "invalid request: expected a JSON-RPC request or notification", nil, http.StatusBadRequest)
		}
		// Notifikasi tidak pernah dibalas, termasuk yang malformed: JSON-RPC
		// melarang respons untuk pesan tanpa id.
		return nil, nil
	}
	if !validRequestID(idRaw) {
		return nil, newErrorReply(nil, codeInvalidRequest, "invalid request: id must be a non-null string or integer", nil, http.StatusBadRequest)
	}
	if token, ok := fields["jsonrpc"]; !ok || !isJSONString(token, "2.0") {
		return nil, newErrorReply(idRaw, codeInvalidRequest, `invalid request: jsonrpc must be "2.0"`, nil, http.StatusBadRequest)
	}
	methodRaw, ok := fields["method"]
	if !ok {
		return nil, newErrorReply(idRaw, codeInvalidRequest, "invalid request: missing method", nil, http.StatusBadRequest)
	}
	var method string
	if err := json.Unmarshal(methodRaw, &method); err != nil || method == "" || len(method) > maxMethodBytes {
		return nil, newErrorReply(idRaw, codeInvalidRequest, "invalid request: method must be a non-empty string of at most 256 bytes", nil, http.StatusBadRequest)
	}

	paramsRaw := fields["params"]
	params, reply := parseParams(paramsRaw, idRaw)
	if reply != nil {
		return nil, reply
	}
	modern, version, reply := parseRequestMeta(params, idRaw)
	if reply != nil {
		return nil, reply
	}
	req := &rpcRequest{
		ID:      idRaw,
		Method:  method,
		Params:  paramsRaw,
		modern:  modern,
		version: version,
	}
	if rawName, ok := params["name"]; ok {
		if err := json.Unmarshal(rawName, &req.name); err == nil {
			req.hasName = true
		}
	}
	return req, nil
}

// parseParams memastikan params adalah objek JSON bila ada. params yang
// hilang diperlakukan sebagai objek kosong.
func parseParams(raw json.RawMessage, id json.RawMessage) (map[string]json.RawMessage, *rpcReply) {
	if len(raw) == 0 {
		return nil, nil
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return nil, newErrorReply(id, codeInvalidParams, "invalid params: params must be a JSON object", nil, http.StatusBadRequest)
	}
	var params map[string]json.RawMessage
	if err := json.Unmarshal(trimmed, &params); err != nil {
		return nil, newErrorReply(id, codeInvalidParams, "invalid params: "+err.Error(), nil, http.StatusBadRequest)
	}
	return params, nil
}

// parseRequestMeta mengembalikan era, versi, dan error untuk field _meta yang
// wajib. _meta tanpa field io.modelcontextprotocol/* tetap dianggap legacy
// supaya progressToken dan metadata lama tidak memicu jalur modern.
func parseRequestMeta(params map[string]json.RawMessage, id json.RawMessage) (bool, string, *rpcReply) {
	rawMeta, ok := params["_meta"]
	if !ok {
		return false, "", nil
	}
	trimmed := bytes.TrimSpace(rawMeta)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return false, "", newErrorReply(id, codeInvalidParams, "invalid params: _meta must be a JSON object", nil, http.StatusBadRequest)
	}
	var meta map[string]json.RawMessage
	if err := json.Unmarshal(trimmed, &meta); err != nil {
		return false, "", newErrorReply(id, codeInvalidParams, "invalid params: "+err.Error(), nil, http.StatusBadRequest)
	}
	modern := false
	for key := range meta {
		if strings.HasPrefix(key, metaPrefix) {
			modern = true
			break
		}
	}
	if !modern {
		return false, "", nil
	}

	versionRaw, ok := meta[metaProtocolVersionKey]
	if !ok {
		return true, "", newErrorReply(id, codeInvalidParams, "invalid params: missing required _meta field "+metaProtocolVersionKey, nil, http.StatusBadRequest)
	}
	var version string
	if err := json.Unmarshal(versionRaw, &version); err != nil || version == "" {
		return true, "", newErrorReply(id, codeInvalidParams, "invalid params: "+metaProtocolVersionKey+" must be a non-empty string", nil, http.StatusBadRequest)
	}
	capabilitiesRaw, ok := meta[metaClientCapabilitiesKey]
	if !ok {
		return true, version, newErrorReply(id, codeInvalidParams, "invalid params: missing required _meta field "+metaClientCapabilitiesKey, nil, http.StatusBadRequest)
	}
	capabilities := bytes.TrimSpace(capabilitiesRaw)
	if len(capabilities) == 0 || capabilities[0] != '{' {
		return true, version, newErrorReply(id, codeInvalidParams, "invalid params: "+metaClientCapabilitiesKey+" must be a JSON object", nil, http.StatusBadRequest)
	}
	if version != modernProtocol {
		return true, version, newErrorReply(id, codeUnsupportedVersion, "Unsupported protocol version", map[string]any{
			"supported": supportedProtocolVersions,
			"requested": version,
		}, http.StatusBadRequest)
	}
	if infoRaw, ok := meta[metaClientInfoKey]; ok {
		if err := validateClientInfo(infoRaw); err != nil {
			return true, version, newErrorReply(id, codeInvalidParams, "invalid params: "+err.Error(), nil, http.StatusBadRequest)
		}
	}
	return true, version, nil
}

// validateClientInfo memeriksa bentuk clientInfo tanpa mewajibkan field
// name/version: server tidak memakai clientInfo untuk keputusan apa pun, jadi
// tipe yang salah ditolak tetapi metadata yang tidak lengkap tidak memutus
// request.
func validateClientInfo(raw json.RawMessage) error {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return fmt.Errorf("%s must be a JSON object", metaClientInfoKey)
	}
	var info map[string]json.RawMessage
	if err := json.Unmarshal(trimmed, &info); err != nil {
		return fmt.Errorf("%s must be a JSON object", metaClientInfoKey)
	}
	for _, field := range []string{"name", "version"} {
		value, ok := info[field]
		if !ok {
			continue
		}
		var text string
		if err := json.Unmarshal(value, &text); err != nil {
			return fmt.Errorf("%s.%s must be a string", metaClientInfoKey, field)
		}
	}
	return nil
}

func newErrorReply(id json.RawMessage, code int, message string, data any, status int) *rpcReply {
	if !validRequestID(id) {
		id = json.RawMessage("null")
	}
	if status == 0 {
		status = http.StatusBadRequest
	}
	body, err := json.Marshal(rpcResponse{
		JSONRPC: "2.0",
		ID:      id,
		Error:   &rpcError{Code: code, Message: message, Data: data},
	})
	if err != nil {
		return &rpcReply{
			body:   []byte(`{"jsonrpc":"2.0","id":null,"error":{"code":-32603,"message":"internal error"}}`),
			status: http.StatusInternalServerError,
		}
	}
	return &rpcReply{body: body, status: status}
}

func newResultReply(id json.RawMessage, result any) *rpcReply {
	body, err := json.Marshal(rpcResponse{JSONRPC: "2.0", ID: id, Result: result})
	if err != nil {
		return newErrorReply(id, codeInternalError, "internal error", nil, http.StatusInternalServerError)
	}
	return &rpcReply{body: body, status: http.StatusOK}
}

// validRequestID menerima string atau integer JSON non-null. ID pecahan
// ditolak karena MCP membatasi ID request ke string atau integer.
func validRequestID(raw json.RawMessage) bool {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return false
	}
	if trimmed[0] == '"' {
		var text string
		return json.Unmarshal(trimmed, &text) == nil
	}
	return isIntegerToken(trimmed)
}

func isIntegerToken(raw []byte) bool {
	if len(raw) == 0 {
		return false
	}
	index := 0
	if raw[0] == '-' {
		index++
		if index == len(raw) {
			return false
		}
	}
	for ; index < len(raw); index++ {
		if raw[index] < '0' || raw[index] > '9' {
			return false
		}
	}
	return true
}

func isJSONString(raw json.RawMessage, want string) bool {
	var text string
	return json.Unmarshal(raw, &text) == nil && text == want
}
