package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"time"
)

const (
	defaultMaxHTTPBodyBytes     = 1 << 20
	defaultMaxHTTPResponseBytes = 16 << 20
	defaultMaxConcurrentHTTP    = 32
	defaultHTTPRequestTimeout   = 30 * time.Second
)

// HTTPOptions mengatur transport Streamable HTTP. Nilai nol memakai default;
// token kosong berarti tanpa autentikasi (hanya aman untuk loopback).
type HTTPOptions struct {
	Token            string
	AllowedOrigins   []string
	MaxBodyBytes     int64
	MaxResponseBytes int64
	MaxConcurrent    int
	RequestTimeout   time.Duration
}

func (o HTTPOptions) withDefaults() HTTPOptions {
	if o.MaxBodyBytes <= 0 {
		o.MaxBodyBytes = defaultMaxHTTPBodyBytes
	}
	if o.MaxResponseBytes <= 0 {
		o.MaxResponseBytes = defaultMaxHTTPResponseBytes
	}
	if o.MaxConcurrent <= 0 {
		o.MaxConcurrent = defaultMaxConcurrentHTTP
	}
	if o.RequestTimeout <= 0 {
		o.RequestTimeout = defaultHTTPRequestTimeout
	}
	return o
}

// httpTransport tidak menyimpan state protokol: tidak ada sesi, GET stream,
// atau SSE. Satu-satunya state adalah slot konkurensi.
type httpTransport struct {
	server  *Server
	opts    HTTPOptions
	allowed map[string]struct{}
	slots   chan struct{}
}

// StreamableHTTPHandler mengembalikan handler MCP 2026-07-28 di /mcp dan
// /healthz. Origin divalidasi sebelum autentikasi agar DNS rebinding tidak
// dapat memakai token yang sudah ada di browser.
func (s *Server) StreamableHTTPHandler(opts HTTPOptions) (http.Handler, error) {
	opts = opts.withDefaults()
	allowed, err := buildAllowedOrigins(opts.AllowedOrigins)
	if err != nil {
		return nil, err
	}
	transport := &httpTransport{
		server:  s,
		opts:    opts,
		allowed: allowed,
		slots:   make(chan struct{}, opts.MaxConcurrent),
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", transport.handleHealth)
	mux.HandleFunc("/mcp", transport.handleMCP)
	return mux, nil
}

// HTTPHandler mempertahankan API lama untuk pemanggil yang hanya membutuhkan
// token; opsi lain memakai default.
func (s *Server) HTTPHandler(token string) http.Handler {
	handler, err := s.StreamableHTTPHandler(HTTPOptions{Token: token})
	if err != nil {
		panic("gotorch-mcp: default HTTP options invalid: " + err.Error())
	}
	return handler
}

func (t *httpTransport) handleHealth(w http.ResponseWriter, r *http.Request) {
	if !originAllowed(r, t.allowed) {
		writeHTTPError(w, http.StatusForbidden, nil, codeInvalidRequest, "forbidden origin")
		return
	}
	if r.Method != http.MethodGet {
		w.Header().Set("Allow", http.MethodGet)
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	_, _ = w.Write([]byte("ok\n"))
}

func (t *httpTransport) handleMCP(w http.ResponseWriter, r *http.Request) {
	if !originAllowed(r, t.allowed) {
		writeHTTPError(w, http.StatusForbidden, nil, codeInvalidRequest, "forbidden origin")
		return
	}
	bearerValue, hasBearer := bearerTokenValue(r.Header.Get("Authorization"))
	transportAuthorized := bearerAuthorized(r.Header.Get("Authorization"), t.opts.Token)
	var principalCaller RuntimeCaller
	hasPrincipal := false
	if hasBearer {
		if caller, ok := t.server.callerForBearerToken(bearerValue); ok {
			transportAuthorized = true
			principalCaller, hasPrincipal = caller, true
		}
	}
	if !transportAuthorized {
		w.Header().Set("WWW-Authenticate", `Bearer realm="gotorch-mcp"`)
		writeHTTPError(w, http.StatusUnauthorized, nil, codeInvalidRequest, "unauthorized")
		return
	}
	if r.Method != http.MethodPost {
		// Termasuk GET/DELETE dari klien 2025-03-26 yang memakai sesi dan
		// standalone stream; revisi ini tidak memilikinya.
		w.Header().Set("Allow", http.MethodPost)
		writeHTTPError(w, http.StatusMethodNotAllowed, nil, codeInvalidRequest, "Streamable HTTP accepts POST only")
		return
	}
	if !isJSONContentType(r.Header.Get("Content-Type")) {
		writeHTTPError(w, http.StatusUnsupportedMediaType, nil, codeInvalidRequest, "content type must be application/json")
		return
	}
	if !acceptsJSON(r.Header.Get("Accept")) {
		writeHTTPError(w, http.StatusNotAcceptable, nil, codeInvalidRequest, "client must accept application/json")
		return
	}
	if !t.acquire() {
		w.Header().Set("Retry-After", "1")
		writeHTTPError(w, http.StatusServiceUnavailable, nil, codeInternalError, "server busy")
		return
	}
	defer t.release()

	ctx, cancel := context.WithTimeout(r.Context(), t.opts.RequestTimeout)
	defer cancel()
	if !hasPrincipal {
		if caller, ok := t.server.callerFromTrustedHeader(r); ok {
			principalCaller, hasPrincipal = caller, true
		}
	}
	if hasPrincipal {
		ctx = withRuntimeCaller(ctx, principalCaller)
	}

	body, err := io.ReadAll(io.LimitReader(r.Body, t.opts.MaxBodyBytes+1))
	if err != nil {
		writeHTTPError(w, http.StatusBadRequest, nil, codeParseError, "read request body failed")
		return
	}
	if int64(len(body)) > t.opts.MaxBodyBytes {
		writeHTTPError(w, http.StatusRequestEntityTooLarge, nil, codeInvalidRequest, "request body too large")
		return
	}

	req, reply := parseEnvelope(body)
	if req == nil && reply == nil {
		// Notifikasi: revisi ini tidak mendefinisikan header wajib untuk
		// notifikasi, jadi pesan diterima tanpa body.
		w.WriteHeader(http.StatusAccepted)
		return
	}
	if reply == nil {
		reply = validateHeaders(r, req)
	}
	if reply == nil {
		reply = t.server.dispatch(ctx, req)
	}
	if reply == nil {
		w.WriteHeader(http.StatusAccepted)
		return
	}
	if req != nil {
		if err := ctx.Err(); err != nil {
			if errors.Is(err, context.DeadlineExceeded) {
				writeHTTPError(w, http.StatusGatewayTimeout, req.id, codeInternalError, "request timed out")
			}
			return
		}
	}
	t.writeReply(w, reply)
}

// validateHeaders mencocokkan header transport dengan body dan memastikan
// klien yang mengklaim era modern benar-benar mengirim metadata per-request.
// Klien legacy 2025-03-26 tidak mengirim header ini sama sekali.
func validateHeaders(r *http.Request, req *rpcRequest) *rpcReply {
	if req == nil {
		return nil
	}
	headerVersion := r.Header.Get("MCP-Protocol-Version")
	switch headerVersion {
	case "":
		if req.modern {
			return headerMismatchReply(req.id, "missing required header MCP-Protocol-Version")
		}
		return nil // klien legacy pra-2025-06-18
	case legacyProtocol:
		if req.modern {
			return headerMismatchReply(req.id, fmt.Sprintf("MCP-Protocol-Version header %q does not match body value %q", headerVersion, req.version))
		}
		return nil // klien yang secara eksplisit memakai versi legacy
	case modernProtocol:
		if !req.modern {
			// Header mengklaim 2026-07-28 tetapi body tidak membawa _meta
			// wajib; jangan diam-diam melayani sebagai legacy.
			return newErrorReply(req.id, codeInvalidParams, "invalid params: missing required _meta field "+metaProtocolVersionKey, nil, http.StatusBadRequest)
		}
	default:
		return newErrorReply(req.id, codeUnsupportedVersion, "Unsupported protocol version", map[string]any{
			"supported": supportedProtocolVersions,
			"requested": headerVersion,
		}, http.StatusBadRequest)
	}
	if req.version != headerVersion {
		return headerMismatchReply(req.id, fmt.Sprintf("MCP-Protocol-Version header %q does not match body value %q", headerVersion, req.version))
	}
	method := r.Header.Get("Mcp-Method")
	switch {
	case method == "":
		return headerMismatchReply(req.id, "missing required header Mcp-Method")
	case method != req.method:
		return headerMismatchReply(req.id, fmt.Sprintf("Mcp-Method header %q does not match body value %q", method, req.method))
	}
	if req.method != "tools/call" {
		return nil
	}
	name := r.Header.Get("Mcp-Name")
	if name == "" {
		return headerMismatchReply(req.id, "missing required header Mcp-Name")
	}
	decoded, err := decodeHeaderValue(name)
	if err != nil {
		return headerMismatchReply(req.id, "Mcp-Name: "+err.Error())
	}
	if !req.hasName || decoded != req.name {
		return headerMismatchReply(req.id, fmt.Sprintf("Mcp-Name header %q does not match body value %q", decoded, req.name))
	}
	return nil
}

func headerMismatchReply(id json.RawMessage, detail string) *rpcReply {
	return newErrorReply(id, codeHeaderMismatch, "Header mismatch: "+detail, nil, http.StatusBadRequest)
}

func (t *httpTransport) writeReply(w http.ResponseWriter, reply *rpcReply) {
	if int64(len(reply.body)) > t.opts.MaxResponseBytes {
		writeHTTPError(w, http.StatusInternalServerError, nil, codeInternalError, "response exceeds size limit")
		return
	}
	status := reply.status
	if status == 0 {
		status = http.StatusOK
	}
	writeJSON(w, status, reply.body)
}

func writeHTTPError(w http.ResponseWriter, status int, id json.RawMessage, code int, message string) {
	reply := newErrorReply(id, code, message, nil, status)
	writeJSON(w, status, reply.body)
}

func writeJSON(w http.ResponseWriter, status int, body []byte) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(status)
	_, _ = w.Write(body)
}
