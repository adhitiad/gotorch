package main

import (
	"encoding/json"
	"io"
	"net/http"
)

const maxHTTPBodyBytes = 1 << 20

// maxBodyBytes mengembalikan batas body yang efektif.
func (o HTTPOptions) maxBodyBytes() int {
	if o.MaxBodyBytes > 0 {
		return o.MaxBodyBytes
	}
	return maxHTTPBodyBytes
}

// HTTPOptions mengonfigurasi transport HTTP MCP.
type HTTPOptions struct {
	// MaxBodyBytes membatasi ukuran body request JSON-RPC. Nol berarti pakai default (1 MiB).
	MaxBodyBytes int
	// MaxResponseBytes membatasi ukuran body respons JSON-RPC. Nol berarti tidak ada batasan tambahan.
	MaxResponseBytes int
	// MaxConcurrent membatasi jumlah permintaan HTTP yang diproses bersamaan. Nol berarti tidak terbatas.
	MaxConcurrent int
	// AllowedOrigins adalah daftar origin yang diizinkan untuk CORS. Kosong berarti semua origin diizinkan (hanya loopback disarankan).
	// Origin harus memiliki skema http/https dan tidak boleh mengandung path. Loopback (127.0.0.1, ::1, localhost) selalu diizinkan.
	AllowedOrigins []string
	// Token adalah bearer token untuk autentikasi /mcp. Kosong berarti tidak ada autentikasi (hanya loopback disarankan).
	Token string
}

// StreamableHTTPHandler mengekspos server MCP lewat HTTP Streamable Transport
// (POST /mcp untuk pesan, GET /mcp untuk SSE, DELETE /mcp untuk terminate
// sesi) dan /healthz. Bila Token diberikan, setiap permintaan /mcp wajib
// membawa header Authorization: Bearer <token>.
func (s *Server) StreamableHTTPHandler(opts HTTPOptions) (http.Handler, error) {
	allowed, err := buildAllowedOrigins(opts.AllowedOrigins)
	if err != nil {
		return nil, err
	}
	maxBody := opts.maxBodyBytes()
	var transport *httpTransport
	if opts.MaxConcurrent > 0 {
		transport = &httpTransport{slots: make(chan struct{}, opts.MaxConcurrent)}
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		_, _ = w.Write([]byte("ok\n"))
	})
	mux.HandleFunc("/mcp", func(w http.ResponseWriter, r *http.Request) {
		// CORS preflight
		if r.Method == http.MethodOptions {
			w.Header().Set("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
			w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization, MCP-Protocol-Version, Mcp-Session-Id")
			if originAllowed(r, allowed) {
				w.Header().Set("Access-Control-Allow-Origin", r.Header.Get("Origin"))
			}
			w.WriteHeader(http.StatusNoContent)
			return
		}
		// Origin validation (pertahanan DNS rebinding; loopback selalu diterima).
		if !originAllowed(r, allowed) {
			writeJSONRPCError(w, nil, codeInvalidRequest, "origin not allowed", http.StatusForbidden)
			return
		}
		// Bearer token auth
		if opts.Token != "" {
			auth := r.Header.Get("Authorization")
			if auth != "Bearer "+opts.Token {
				w.Header().Set("Content-Type", "application/json")
				w.Header().Set("WWW-Authenticate", `Bearer realm="gotorch-mcp"`)
				w.WriteHeader(http.StatusUnauthorized)
				_ = json.NewEncoder(w).Encode(map[string]any{
					"jsonrpc": "2.0",
					"error": map[string]any{
						"code":    codeInvalidRequest,
						"message": "unauthorized",
					},
				})
				return
			}
		}
		switch r.Method {
		case http.MethodPost:
			// Batas konkuren: jika slot penuh, balas 503 dengan Retry-After.
			if transport != nil {
				if !transport.acquire() {
					w.Header().Set("Content-Type", "application/json")
					w.Header().Set("Retry-After", "1")
					w.WriteHeader(http.StatusServiceUnavailable)
					_ = json.NewEncoder(w).Encode(map[string]any{
						"jsonrpc": "2.0",
						"id":      nil,
						"error": map[string]any{
							"code":    codeInternalError,
							"message": "concurrency limit exceeded",
						},
					})
					return
				}
				defer transport.release()
			}
			body, err := io.ReadAll(io.LimitReader(r.Body, int64(maxBody+1)))
			if err != nil {
				writeJSONRPCError(w, nil, codeInvalidRequest, "read body: "+err.Error(), http.StatusBadRequest)
				return
			}
			if len(body) > maxBody {
				writeJSONRPCError(w, nil, codeInvalidRequest, "request too large", http.StatusRequestEntityTooLarge)
				return
			}
			reply, err := s.handleMessage(r.Context(), body)
			if err != nil {
				writeJSONRPCError(w, nil, codeInternalError, "internal error", http.StatusInternalServerError)
				return
			}
			if reply == nil {
				w.WriteHeader(http.StatusAccepted)
				return
			}
			// Batas ukuran respons.
			if opts.MaxResponseBytes > 0 && int64(len(reply.body)) > int64(opts.MaxResponseBytes) {
				writeJSONRPCError(w, nil, codeInternalError, "response too large", http.StatusInternalServerError)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(reply.status)
			_, _ = w.Write(reply.body)
		case http.MethodGet:
			// Streamable HTTP: SSE endpoint. Kembalikan 200 dengan content type
			// text/event-stream agar klien tahu ini adalah endpoint stream.
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			w.WriteHeader(http.StatusOK)
		case http.MethodDelete:
			// Terminate sesi (tidak ada state sesi, hanya mengakui).
			w.WriteHeader(http.StatusOK)
		default:
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		}
	})
	return mux, nil
}

// HTTPHandler (legacy) mengekspos server MCP lewat HTTP POST JSON pada /mcp dan
// /healthz. Bila token diberikan, setiap permintaan /mcp wajib membawa
// header Authorization: Bearer <token>. Ini adalah transport remote untuk
// agent online; untuk pemakaian lokal, transport stdio lebih sederhana
// dan tidak membuka permukaan jaringan apa pun.
func (s *Server) HTTPHandler(token string) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		_, _ = w.Write([]byte("ok\n"))
	})
	mux.HandleFunc("/mcp", func(w http.ResponseWriter, r *http.Request) {
		if token != "" && r.Header.Get("Authorization") != "Bearer "+token {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		body, err := io.ReadAll(io.LimitReader(r.Body, maxHTTPBodyBytes+1))
		if err != nil {
			http.Error(w, "read body: "+err.Error(), http.StatusBadRequest)
			return
		}
		if len(body) > maxHTTPBodyBytes {
			http.Error(w, "request too large", http.StatusRequestEntityTooLarge)
			return
		}
		resp, err := s.Handle(r.Context(), body)
		if err != nil {
			http.Error(w, "internal error", http.StatusInternalServerError)
			return
		}
		if resp == nil {
			w.WriteHeader(http.StatusAccepted)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(resp)
	})
	return mux
}

// writeJSONRPCError menulis respons JSON-RPC error dengan status yang diberikan.
func writeJSONRPCError(w http.ResponseWriter, id any, code int, message string, status int) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"jsonrpc": "2.0",
		"id":      id,
		"error": map[string]any{
			"code":    code,
			"message": message,
		},
	})
}
