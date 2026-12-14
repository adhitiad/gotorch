package main

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

type httpResult struct {
	status int
	header http.Header
	body   []byte
}

func newTestHTTP(t *testing.T, opts HTTPOptions) (string, *http.Client) {
	t.Helper()
	handler, err := NewServer(testCatalog(t)).StreamableHTTPHandler(opts)
	if err != nil {
		t.Fatalf("StreamableHTTPHandler: %v", err)
	}
	server := httptest.NewServer(handler)
	t.Cleanup(server.Close)
	return server.URL, server.Client()
}

func doHTTP(t *testing.T, client *http.Client, method, url, body string, headers map[string]string) httpResult {
	t.Helper()
	var reader io.Reader
	if body != "" {
		reader = strings.NewReader(body)
	}
	req, err := http.NewRequest(method, url, reader)
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	for key, value := range headers {
		req.Header.Set(key, value)
	}
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("%s %s: %v", method, url, err)
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read body: %v", err)
	}
	return httpResult{status: resp.StatusCode, header: resp.Header, body: data}
}

func baseHTTPHeaders() map[string]string {
	return map[string]string{
		"Content-Type": "application/json",
		"Accept":       "application/json, text/event-stream",
	}
}

func modernHTTPHeaders(method, name string) map[string]string {
	headers := baseHTTPHeaders()
	headers["MCP-Protocol-Version"] = modernProtocol
	headers["Mcp-Method"] = method
	if name != "" {
		headers["Mcp-Name"] = name
	}
	return headers
}

func headersWith(key, value string) map[string]string {
	headers := modernHTTPHeaders("server/discover", "")
	headers[key] = value
	return headers
}

func withoutHeader(headers map[string]string, key string) map[string]string {
	clone := make(map[string]string, len(headers))
	for k, v := range headers {
		if k != key {
			clone[k] = v
		}
	}
	return clone
}

func modernToolCallBody(id, name string) string {
	return `{"jsonrpc":"2.0","id":` + id + `,"method":"tools/call","params":{"name":"` + name +
		`","arguments":{"name":"storage","language":"en"},"_meta":{"` + metaProtocolVersionKey + `":"` +
		modernProtocol + `","` + metaClientCapabilitiesKey + `":{}}}}`
}

func rpcErrorCode(t *testing.T, result httpResult) int {
	t.Helper()
	var envelope struct {
		Error *struct {
			Code int `json:"code"`
		} `json:"error"`
	}
	if err := json.Unmarshal(result.body, &envelope); err != nil {
		t.Fatalf("unmarshal error body %s: %v", result.body, err)
	}
	if envelope.Error == nil {
		t.Fatalf("expected JSON-RPC error, body=%s", result.body)
	}
	return envelope.Error.Code
}

func TestHTTPModernRoundTrip(t *testing.T) {
	base, client := newTestHTTP(t, HTTPOptions{})
	url := base + "/mcp"

	discover := doHTTP(t, client, http.MethodPost, url, modernRequest("1", "server/discover", modernProtocol, "{}"), modernHTTPHeaders("server/discover", ""))
	if discover.status != http.StatusOK {
		t.Fatalf("discover status=%d body=%s", discover.status, discover.body)
	}
	if got := discover.header.Get("Content-Type"); got != "application/json" {
		t.Fatalf("discover Content-Type=%q", got)
	}
	if !strings.Contains(string(discover.body), `"resultType":"complete"`) {
		t.Fatalf("discover body=%s", discover.body)
	}

	list := doHTTP(t, client, http.MethodPost, url, modernRequest("2", "tools/list", modernProtocol, "{}"), modernHTTPHeaders("tools/list", ""))
	if list.status != http.StatusOK {
		t.Fatalf("tools/list status=%d body=%s", list.status, list.body)
	}

	call := doHTTP(t, client, http.MethodPost, url, modernToolCallBody("3", "get_package_docs"), modernHTTPHeaders("tools/call", "get_package_docs"))
	if call.status != http.StatusOK || !strings.Contains(string(call.body), "Hello storage docs") {
		t.Fatalf("tools/call status=%d body=%s", call.status, call.body)
	}

	unknown := doHTTP(t, client, http.MethodPost, url, modernRequest("4", "ping", modernProtocol, "{}"), modernHTTPHeaders("ping", ""))
	if unknown.status != http.StatusNotFound {
		t.Fatalf("unknown method status=%d want 404 body=%s", unknown.status, unknown.body)
	}
	if code := rpcErrorCode(t, unknown); code != codeMethodNotFound {
		t.Fatalf("unknown method code=%d want %d", code, codeMethodNotFound)
	}

	notifications := map[string]string{
		"plain": `{"jsonrpc":"2.0","method":"notifications/initialized"}`,
		"modern without headers": `{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"_meta":{"` +
			metaProtocolVersionKey + `":"` + modernProtocol + `","` + metaClientCapabilitiesKey + `":{}}}}`,
	}
	for name, body := range notifications {
		result := doHTTP(t, client, http.MethodPost, url, body, baseHTTPHeaders())
		if result.status != http.StatusAccepted || len(result.body) != 0 {
			t.Fatalf("%s notification status=%d body=%q want 202/empty", name, result.status, result.body)
		}
	}
}

func TestHTTPHeaderValidation(t *testing.T) {
	base, client := newTestHTTP(t, HTTPOptions{})
	url := base + "/mcp"
	discoverBody := modernRequest("11", "server/discover", modernProtocol, "{}")

	cases := []struct {
		name    string
		body    string
		headers map[string]string
		status  int
		code    int
	}{
		{
			name:    "missing version header",
			body:    discoverBody,
			headers: withoutHeader(modernHTTPHeaders("server/discover", ""), "MCP-Protocol-Version"),
			status:  http.StatusBadRequest,
			code:    codeHeaderMismatch,
		},
		{
			name:    "missing method header",
			body:    discoverBody,
			headers: withoutHeader(modernHTTPHeaders("server/discover", ""), "Mcp-Method"),
			status:  http.StatusBadRequest,
			code:    codeHeaderMismatch,
		},
		{
			name:    "method mismatch",
			body:    discoverBody,
			headers: modernHTTPHeaders("tools/list", ""),
			status:  http.StatusBadRequest,
			code:    codeHeaderMismatch,
		},
		{
			name:    "modern header without meta",
			body:    `{"jsonrpc":"2.0","id":"12","method":"tools/list"}`,
			headers: modernHTTPHeaders("tools/list", ""),
			status:  http.StatusBadRequest,
			code:    codeInvalidParams,
		},
		{
			name:    "missing mcp-name",
			body:    modernToolCallBody("13", "get_package_docs"),
			headers: modernHTTPHeaders("tools/call", ""),
			status:  http.StatusBadRequest,
			code:    codeHeaderMismatch,
		},
		{
			name:    "wrong mcp-name",
			body:    modernToolCallBody("14", "get_package_docs"),
			headers: modernHTTPHeaders("tools/call", "list_packages"),
			status:  http.StatusBadRequest,
			code:    codeHeaderMismatch,
		},
		{
			name:    "unsupported version header",
			body:    discoverBody,
			headers: headersWith("MCP-Protocol-Version", "2025-11-25"),
			status:  http.StatusBadRequest,
			code:    codeUnsupportedVersion,
		},
		{
			name:    "legacy version header with modern body",
			body:    discoverBody,
			headers: headersWith("MCP-Protocol-Version", legacyProtocol),
			status:  http.StatusBadRequest,
			code:    codeHeaderMismatch,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			result := doHTTP(t, client, http.MethodPost, url, tc.body, tc.headers)
			if result.status != tc.status {
				t.Fatalf("status=%d want %d body=%s", result.status, tc.status, result.body)
			}
			if code := rpcErrorCode(t, result); code != tc.code {
				t.Fatalf("code=%d want %d body=%s", code, tc.code, result.body)
			}
		})
	}

	t.Run("base64 mcp-name", func(t *testing.T) {
		encoded := base64.StdEncoding.EncodeToString([]byte("get_package_docs"))
		headers := modernHTTPHeaders("tools/call", base64HeaderPrefix+encoded+base64HeaderSuffix)
		result := doHTTP(t, client, http.MethodPost, url, modernToolCallBody("15", "get_package_docs"), headers)
		if result.status != http.StatusOK {
			t.Fatalf("status=%d body=%s", result.status, result.body)
		}
	})

	t.Run("malformed base64 mcp-name", func(t *testing.T) {
		headers := modernHTTPHeaders("tools/call", base64HeaderPrefix+"%%%"+base64HeaderSuffix)
		result := doHTTP(t, client, http.MethodPost, url, modernToolCallBody("16", "get_package_docs"), headers)
		if result.status != http.StatusBadRequest || rpcErrorCode(t, result) != codeHeaderMismatch {
			t.Fatalf("status=%d body=%s", result.status, result.body)
		}
	})
}

func TestHTTPContentNegotiation(t *testing.T) {
	base, client := newTestHTTP(t, HTTPOptions{})
	url := base + "/mcp"
	body := modernRequest("21", "server/discover", modernProtocol, "{}")

	cases := []struct {
		name    string
		headers map[string]string
		status  int
		code    int
	}{
		{
			name:    "missing content type",
			headers: withoutHeader(modernHTTPHeaders("server/discover", ""), "Content-Type"),
			status:  http.StatusUnsupportedMediaType,
			code:    codeInvalidRequest,
		},
		{
			name:    "wrong content type",
			headers: headersWith("Content-Type", "text/plain"),
			status:  http.StatusUnsupportedMediaType,
			code:    codeInvalidRequest,
		},
		{
			name:    "json with charset",
			headers: headersWith("Content-Type", "application/json; charset=utf-8"),
			status:  http.StatusOK,
		},
		{
			name:    "sse only accept",
			headers: headersWith("Accept", "text/event-stream"),
			status:  http.StatusNotAcceptable,
			code:    codeInvalidRequest,
		},
		{
			name:    "json accept",
			headers: headersWith("Accept", "application/json"),
			status:  http.StatusOK,
		},
		{
			name:    "wildcard accept",
			headers: headersWith("Accept", "*/*"),
			status:  http.StatusOK,
		},
		{
			name:    "no accept",
			headers: withoutHeader(modernHTTPHeaders("server/discover", ""), "Accept"),
			status:  http.StatusOK,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			result := doHTTP(t, client, http.MethodPost, url, body, tc.headers)
			if result.status != tc.status {
				t.Fatalf("status=%d want %d body=%s", result.status, tc.status, result.body)
			}
			if tc.code != 0 {
				if code := rpcErrorCode(t, result); code != tc.code {
					t.Fatalf("code=%d want %d body=%s", code, tc.code, result.body)
				}
			}
		})
	}
}

func TestHTTPMethodRouting(t *testing.T) {
	base, client := newTestHTTP(t, HTTPOptions{})
	for _, method := range []string{http.MethodGet, http.MethodDelete, http.MethodPut, http.MethodPatch} {
		result := doHTTP(t, client, method, base+"/mcp", "", baseHTTPHeaders())
		if result.status != http.StatusMethodNotAllowed {
			t.Fatalf("%s /mcp status=%d want 405", method, result.status)
		}
		if got := result.header.Get("Allow"); got != http.MethodPost {
			t.Fatalf("%s /mcp Allow=%q want POST", method, got)
		}
		if code := rpcErrorCode(t, result); code != codeInvalidRequest {
			t.Fatalf("%s /mcp code=%d want %d", method, code, codeInvalidRequest)
		}
	}

	if result := doHTTP(t, client, http.MethodPost, base+"/healthz", "", nil); result.status != http.StatusMethodNotAllowed {
		t.Fatalf("POST /healthz status=%d want 405", result.status)
	}
	health := doHTTP(t, client, http.MethodGet, base+"/healthz", "", nil)
	if health.status != http.StatusOK || string(health.body) != "ok\n" {
		t.Fatalf("GET /healthz status=%d body=%q", health.status, health.body)
	}

	evilHealth := doHTTP(t, client, http.MethodGet, base+"/healthz", "", map[string]string{"Origin": "https://evil.example"})
	if evilHealth.status != http.StatusForbidden {
		t.Fatalf("GET /healthz with unsafe origin status=%d want 403", evilHealth.status)
	}
}

func TestHTTPMalformedFraming(t *testing.T) {
	base, client := newTestHTTP(t, HTTPOptions{})
	url := base + "/mcp"
	cases := []struct {
		name   string
		body   string
		status int
		code   int
	}{
		{"invalid json", `{`, http.StatusBadRequest, codeParseError},
		{"batch array", `[]`, http.StatusBadRequest, codeInvalidRequest},
		{"null body", `null`, http.StatusBadRequest, codeInvalidRequest},
		{"client response", `{"jsonrpc":"2.0","result":{}}`, http.StatusBadRequest, codeInvalidRequest},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			result := doHTTP(t, client, http.MethodPost, url, tc.body, baseHTTPHeaders())
			if result.status != tc.status {
				t.Fatalf("status=%d want %d body=%s", result.status, tc.status, result.body)
			}
			if code := rpcErrorCode(t, result); code != tc.code {
				t.Fatalf("code=%d want %d body=%s", code, tc.code, result.body)
			}
		})
	}
}

func TestHTTPRequestTimeout(t *testing.T) {
	handler, err := NewServer(testCatalog(t)).StreamableHTTPHandler(HTTPOptions{})
	if err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest(http.MethodPost, "/mcp", strings.NewReader(modernRequest("51", "server/discover", modernProtocol, "{}")))
	for key, value := range modernHTTPHeaders("server/discover", "") {
		req.Header.Set(key, value)
	}
	// Deadline yang sudah lewat membatalkan context secara sinkron, sehingga
	// status 504 deterministik tanpa bergantung pada timer.
	ctx, cancel := context.WithDeadline(req.Context(), time.Now().Add(-time.Second))
	defer cancel()
	req = req.WithContext(ctx)

	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, req)
	if recorder.Code != http.StatusGatewayTimeout {
		t.Fatalf("status=%d want 504 body=%s", recorder.Code, recorder.Body.String())
	}
	if code := rpcErrorCode(t, httpResult{status: recorder.Code, body: recorder.Body.Bytes()}); code != codeInternalError {
		t.Fatalf("code=%d want %d", code, codeInternalError)
	}
}

func TestHTTPLegacyClientCompatibility(t *testing.T) {
	base, client := newTestHTTP(t, HTTPOptions{})
	url := base + "/mcp"

	initialize := `{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"old-client","version":"1.0"}}}`
	result := doHTTP(t, client, http.MethodPost, url, initialize, baseHTTPHeaders())
	if result.status != http.StatusOK {
		t.Fatalf("initialize status=%d body=%s", result.status, result.body)
	}
	if !strings.Contains(string(result.body), `"protocolVersion":"`+legacyProtocol+`"`) {
		t.Fatalf("initialize body=%s", result.body)
	}

	ping := doHTTP(t, client, http.MethodPost, url, `{"jsonrpc":"2.0","id":2,"method":"ping"}`, baseHTTPHeaders())
	if ping.status != http.StatusOK || !strings.Contains(string(ping.body), `"result":{}`) {
		t.Fatalf("ping status=%d body=%s", ping.status, ping.body)
	}

	notification := doHTTP(t, client, http.MethodPost, url, `{"jsonrpc":"2.0","method":"notifications/initialized"}`, baseHTTPHeaders())
	if notification.status != http.StatusAccepted || len(notification.body) != 0 {
		t.Fatalf("notification status=%d body=%q", notification.status, notification.body)
	}
}

func TestHTTPIgnoresSessionAndResumeHeaders(t *testing.T) {
	base, client := newTestHTTP(t, HTTPOptions{})
	headers := modernHTTPHeaders("server/discover", "")
	headers["Mcp-Session-Id"] = "legacy-session"
	headers["Last-Event-ID"] = "42"

	result := doHTTP(t, client, http.MethodPost, base+"/mcp", modernRequest("71", "server/discover", modernProtocol, "{}"), headers)
	if result.status != http.StatusOK {
		t.Fatalf("status=%d body=%s", result.status, result.body)
	}
	if got := result.header.Get("Mcp-Session-Id"); got != "" {
		t.Fatalf("server must not issue session ids, got %q", got)
	}
}

func TestHTTPCanceledRequestWritesNothing(t *testing.T) {
	handler, err := NewServer(testCatalog(t)).StreamableHTTPHandler(HTTPOptions{})
	if err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest(http.MethodPost, "/mcp", strings.NewReader(modernRequest("61", "server/discover", modernProtocol, "{}")))
	for key, value := range modernHTTPHeaders("server/discover", "") {
		req.Header.Set(key, value)
	}
	ctx, cancel := context.WithCancel(req.Context())
	cancel()
	req = req.WithContext(ctx)

	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, req)
	if recorder.Body.Len() != 0 {
		t.Fatalf("canceled request wrote body %q", recorder.Body.String())
	}
}

// parsedReply adalah hasil parsing rpcReply dengan Result sebagai json.RawMessage.
type parsedReply struct {
	Result json.RawMessage
	Error  *rpcError
}

// callRPCReply mengirim body JSON-RPC ke Server.Handle dan mengembalikan
// *rpcReply (atau nil untuk notifikasi tanpa respons).
func callRPCReply(t *testing.T, server *Server, body string) *rpcReply {
	t.Helper()
	resp, err := server.Handle(context.Background(), []byte(body))
	if err != nil {
		t.Fatalf("Handle: %v", err)
	}
	if resp == nil {
		return nil
	}
	return &rpcReply{body: resp, status: http.StatusOK}
}

// parseRPCReply mengurai body *rpcReply menjadi parsedReply agar Error dan
// Result dapat diakses langsung dalam tes. Mengembalikan parsedReply kosong
// bila reply nil.
func parseRPCReply(t *testing.T, reply *rpcReply) *parsedReply {
	t.Helper()
	if reply == nil {
		return &parsedReply{}
	}
	var parsed parsedReply
	if err := json.Unmarshal(reply.body, &parsed); err != nil {
		t.Fatalf("parse reply: %v", err)
	}
	return &parsed
}
