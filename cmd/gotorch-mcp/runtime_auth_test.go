// Package main — uji autentikasi principal, propagasi transport, dan audit
// TASK_46 T46.4. Pengujian HTTP berjalan end-to-end melalui
// StreamableHTTPHandler TASK_45 (bukan hanya context yang disuntikkan).
package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/observability"
)

// captureLogSink mengumpulkan record audit yang sudah diredaksi Logger.
type captureLogSink struct {
	mu      sync.Mutex
	records []observability.LogRecord
}

func (s *captureLogSink) Emit(record observability.LogRecord) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.records = append(s.records, record)
	return nil
}

func (s *captureLogSink) snapshot() []observability.LogRecord {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]observability.LogRecord(nil), s.records...)
}

func authTestConfig() RuntimeToolsConfig {
	return RuntimeToolsConfig{
		Enabled:      true,
		ModelAliases: []ModelAlias{{Alias: "qwen-05b", ModelName: "qwen-a", Revision: "abc123"}},
		ToolPolicies: []ToolPolicy{
			{Name: "runtime_status", Enabled: true, AuthorizedRoles: []string{"operator"}},
		},
		Timeouts: TimeoutConfig{MCPRequestTimeout: 10 * time.Second, InferenceTimeout: 10 * time.Second},
	}
}

func withAuthPrincipals(config *RuntimeToolsConfig) {
	config.CallerIdentity = CallerIdentityConfig{
		RequireAuthenticated: true,
		Principals: []CallerPrincipal{
			{ID: "op-1", Roles: []string{"operator"}, TokenEnv: "GOTORCH_MCP_TEST_OP_TOKEN"},
			{ID: "view-1", Roles: []string{"viewer"}, TokenEnv: "GOTORCH_MCP_TEST_VIEW_TOKEN"},
		},
	}
}

// authTestServer membangun server HTTP end-to-end dengan principal dari env,
// model palsu termuat, dan sink audit penangkap.
func authTestServer(t *testing.T, mutate func(*RuntimeToolsConfig)) (string, *captureLogSink) {
	t.Helper()
	t.Setenv("GOTORCH_MCP_TEST_OP_TOKEN", "op-secret-token-value")
	t.Setenv("GOTORCH_MCP_TEST_VIEW_TOKEN", "view-secret-token-value")
	withPrincipals := func(config *RuntimeToolsConfig) {
		withAuthPrincipals(config)
		if mutate != nil {
			mutate(config)
		}
	}
	policy := inferenceTestPolicy(t, withPrincipals)
	models := inferenceTestModels(t, newFakeInferenceBackend(), defaultFakeLimits())
	source := &RegistryRuntimeSource{Policy: policy, Registry: runtimeTestRegistry(t), ReadyFn: models.Ready}
	server := NewServerWithRuntimeModels(testCatalog(t), policy, source, models)
	server.SetRuntimePrincipals(resolveRuntimePrincipals(policy))
	sink := &captureLogSink{}
	logger, err := observability.NewLogger(sink, observability.LevelInfo)
	if err != nil {
		t.Fatal(err)
	}
	server.SetRuntimeAuditLogger(logger)
	handler, err := server.StreamableHTTPHandler(HTTPOptions{Token: "transport-secret"})
	if err != nil {
		t.Fatal(err)
	}
	httpServer := httptest.NewServer(handler)
	t.Cleanup(httpServer.Close)
	return httpServer.URL + "/mcp", sink
}

func httpToolCall(t *testing.T, url string, bearer string, extraHeaders map[string]string, tool string, args string) (int, string, bool) {
	t.Helper()
	body := fmt.Sprintf(
		`{"jsonrpc":"2.0","id":"h1","method":"tools/call","params":{"_meta":{%q:%q,%q:{}},"name":%q,"arguments":%s}}`,
		metaProtocolVersionKey, modernProtocol, metaClientCapabilitiesKey, tool, args)
	request, err := http.NewRequest(http.MethodPost, url, strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set("Accept", "application/json")
	request.Header.Set("MCP-Protocol-Version", modernProtocol)
	request.Header.Set("Mcp-Method", "tools/call")
	request.Header.Set("Mcp-Name", tool)
	request.Header.Set("Authorization", "Bearer "+bearer)
	for name, value := range extraHeaders {
		request.Header.Set(name, value)
	}
	response, err := http.DefaultClient.Do(request)
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	data, err := io.ReadAll(io.LimitReader(response.Body, 1<<20))
	if err != nil {
		t.Fatal(err)
	}
	if response.StatusCode != http.StatusOK {
		return response.StatusCode, string(data), true
	}
	var parsed rpcTestResponse
	if err := json.Unmarshal(data, &parsed); err != nil {
		t.Fatalf("unmarshal HTTP response: %v (%s)", err, data)
	}
	var result struct {
		Content []struct {
			Text string `json:"text"`
		} `json:"content"`
		IsError bool `json:"isError"`
	}
	if err := json.Unmarshal(parsed.Result, &result); err != nil {
		t.Fatalf("unmarshal tool result: %v", err)
	}
	if len(result.Content) == 0 {
		t.Fatalf("tool result has no content: %s", parsed.Result)
	}
	return response.StatusCode, result.Content[0].Text, result.IsError
}

func findAuditRecord(records []observability.LogRecord, tool string) observability.LogRecord {
	for _, record := range records {
		if record.Fields != nil && record.Fields["tool"] == tool {
			return record
		}
	}
	return observability.LogRecord{}
}

func TestHTTPPrincipalTokenAuthenticatesRuntimeTools(t *testing.T) {
	url, sink := authTestServer(t, nil)
	status, text, isError := httpToolCall(t, url, "op-secret-token-value", nil, "runtime_status", `{}`)
	if status != http.StatusOK || isError {
		t.Fatalf("principal token must authenticate runtime tools end-to-end: status=%d text=%s", status, text)
	}
	var runtimeStatus RuntimeStatusInfo
	if err := json.Unmarshal([]byte(text), &runtimeStatus); err != nil {
		t.Fatal(err)
	}
	if runtimeStatus.State != runtimeStateReady || !runtimeStatus.PolicyEnabled {
		t.Fatalf("unexpected runtime status via HTTP principal: %+v", runtimeStatus)
	}
	record := findAuditRecord(sink.snapshot(), "runtime_status")
	if record.Fields["principal"] != "op-1" || record.Fields["decision"] != "allowed" ||
		record.Phase != observability.PhaseFinish || record.Stage != observability.StageToolExecution {
		t.Fatalf("unexpected allowed audit record: %+v", record)
	}
}

func TestHTTPTransportTokenAloneHasNoPrincipal(t *testing.T) {
	url, sink := authTestServer(t, nil)
	status, text, isError := httpToolCall(t, url, "transport-secret", nil, "runtime_status", `{}`)
	if status != http.StatusOK || !isError || text != runtimeToolDeniedMessage {
		t.Fatalf("transport token without principal must be denied for runtime tools: status=%d text=%q", status, text)
	}
	status, text, isError = httpToolCall(t, url, "transport-secret", nil, "list_packages", `{}`)
	if status != http.StatusOK || isError {
		t.Fatalf("doc tools must remain available with transport token: status=%d text=%s", status, text)
	}
	record := findAuditRecord(sink.snapshot(), "runtime_status")
	if record.Fields["decision"] != "denied" || record.Fields["reason"] != "unauthorized" {
		t.Fatalf("unexpected denied audit record: %+v", record)
	}
	if _, present := record.Fields["principal"]; present {
		t.Fatalf("unauthenticated audit record must not carry a principal: %+v", record.Fields)
	}
}

func TestHTTPWrongTokenUnauthorizedAndViewerDenied(t *testing.T) {
	url, sink := authTestServer(t, nil)
	status, _, _ := httpToolCall(t, url, "wrong-token", nil, "runtime_status", `{}`)
	if status != http.StatusUnauthorized {
		t.Fatalf("wrong bearer token must be HTTP 401, got %d", status)
	}
	status, text, isError := httpToolCall(t, url, "view-secret-token-value", nil, "runtime_status", `{}`)
	if status != http.StatusOK || !isError || text != runtimeToolDeniedMessage {
		t.Fatalf("viewer principal must authenticate transport but be denied runtime role: status=%d text=%q", status, text)
	}
	record := findAuditRecord(sink.snapshot(), "runtime_status")
	if record.Fields["principal"] != "view-1" || record.Fields["decision"] != "denied" ||
		record.ErrorCategory != observability.ErrorCategoryUnauthorized {
		t.Fatalf("unexpected viewer denial audit record: %+v", record)
	}
}

func TestHTTPTrustedHeaderPrincipal(t *testing.T) {
	url, _ := authTestServer(t, func(config *RuntimeToolsConfig) {
		config.CallerIdentity.TrustedHeader = "X-Caller-Id"
	})
	status, text, isError := httpToolCall(t, url, "transport-secret",
		map[string]string{"X-Caller-Id": "op-1"}, "runtime_status", `{}`)
	if status != http.StatusOK || isError {
		t.Fatalf("configured trusted header with operator principal must authenticate: status=%d text=%s", status, text)
	}
	status, text, isError = httpToolCall(t, url, "transport-secret",
		map[string]string{"X-Caller-Id": "nobody"}, "runtime_status", `{}`)
	if status != http.StatusOK || !isError || text != runtimeToolDeniedMessage {
		t.Fatalf("unknown trusted-header principal must be denied: status=%d text=%q", status, text)
	}
}

func TestInferenceAuditRedactionEndToEnd(t *testing.T) {
	url, sink := authTestServer(t, nil)
	status, text, isError := httpToolCall(t, url, "op-secret-token-value", nil, "run_bounded_inference",
		`{"alias":"qwen-05b","prompt":"SECRETPRMPT"}`)
	if status != http.StatusOK || isError {
		t.Fatalf("inference via HTTP principal must succeed: status=%d text=%s", status, text)
	}
	records := sink.snapshot()
	record := findAuditRecord(records, "run_bounded_inference")
	if record.Fields["principal"] != "op-1" || record.Fields["decision"] != "allowed" ||
		record.Fields["alias"] != "qwen-05b" || fmt.Sprint(record.Fields["tokens_generated"]) != "16" {
		t.Fatalf("unexpected inference audit record: %+v", record)
	}
	if record.Correlation.ModelID != "qwen-a" || record.Correlation.ModelRevision != "abc123" {
		t.Fatalf("audit correlation must carry model identity only: %+v", record.Correlation)
	}
	encoded, err := json.Marshal(records)
	if err != nil {
		t.Fatal(err)
	}
	for _, leaked := range []string{"SECRETPRMPT", "generated:", "op-secret-token-value", "transport-secret"} {
		if strings.Contains(string(encoded), leaked) {
			t.Fatalf("audit records leak %q: %s", leaked, encoded)
		}
	}
}

func TestResolveRuntimePrincipalsSnapshotRestartSemantics(t *testing.T) {
	policy := inferenceTestPolicy(t, withAuthPrincipals)
	t.Setenv("GOTORCH_MCP_TEST_OP_TOKEN", "token-A")
	// Pastikan variabel principal lain tidak ikut teresolusi dalam uji ini.
	if err := os.Unsetenv("GOTORCH_MCP_TEST_VIEW_TOKEN"); err != nil {
		t.Fatal(err)
	}
	entries := resolveRuntimePrincipals(policy)
	if len(entries) != 1 {
		t.Fatalf("only the principal with a set env token must resolve, got %d entries", len(entries))
	}
	server := NewServer(testCatalog(t))
	server.SetRuntimePrincipals(entries)
	t.Setenv("GOTORCH_MCP_TEST_OP_TOKEN", "token-B")
	if caller, ok := server.callerForBearerToken("token-A"); !ok || caller.Principal != "op-1" {
		t.Fatalf("snapshot token must survive later env change until restart: %+v, %v", caller, ok)
	}
	if _, ok := server.callerForBearerToken("token-B"); ok {
		t.Fatal("rotated token must not be accepted without controlled restart")
	}
	if _, ok := server.callerForBearerToken(""); ok {
		t.Fatal("empty token must never resolve")
	}
	// Principal tanpa token tetap dapat ditemukan by-ID untuk jalur
	// terpercaya (trusted header / stdio), dengan role dari konfigurasi.
	authedServer := NewServerWithRuntimePolicy(testCatalog(t), policy, nil)
	caller, ok := authedServer.callerByID("view-1")
	if !ok || !caller.Authenticated || len(caller.Roles) != 1 || caller.Roles[0] != "viewer" {
		t.Fatalf("callerByID(view-1) = %+v, %v", caller, ok)
	}
	if _, ok := authedServer.callerByID("nobody"); ok {
		t.Fatal("unknown principal ID must not resolve")
	}
	if _, ok := NewServer(testCatalog(t)).callerByID("op-1"); ok {
		t.Fatal("disabled server must not resolve principals by ID")
	}
}

func TestCallerPrincipalValidation(t *testing.T) {
	cases := []struct {
		name      string
		mutate    func(*CallerIdentityConfig)
		wantError bool
	}{
		{"duplicate id", func(c *CallerIdentityConfig) {
			c.Principals = []CallerPrincipal{{ID: "op-1", Roles: []string{"operator"}}, {ID: "op-1", Roles: []string{"viewer"}}}
		}, true},
		{"uppercase id", func(c *CallerIdentityConfig) {
			c.Principals = []CallerPrincipal{{ID: "Op-1", Roles: []string{"operator"}}}
		}, true},
		{"bad token env", func(c *CallerIdentityConfig) {
			c.Principals = []CallerPrincipal{{ID: "op-1", Roles: []string{"operator"}, TokenEnv: "lower-case"}}
		}, true},
		{"role with space", func(c *CallerIdentityConfig) {
			c.Principals = []CallerPrincipal{{ID: "op-1", Roles: []string{"op erator"}}}
		}, true},
		{"empty id", func(c *CallerIdentityConfig) {
			c.Principals = []CallerPrincipal{{ID: "", Roles: []string{"operator"}}}
		}, true},
		{"valid principals", func(c *CallerIdentityConfig) {
			c.Principals = []CallerPrincipal{{ID: "op-1", Roles: []string{"operator"}, TokenEnv: "MY_TOKEN_1"}}
		}, false},
	}
	for _, tc := range cases {
		config := authTestConfig()
		tc.mutate(&config.CallerIdentity)
		_, err := NewRuntimePolicy(config)
		if tc.wantError && err == nil {
			t.Fatalf("%s: expected validation error", tc.name)
		}
		if !tc.wantError && err != nil {
			t.Fatalf("%s: unexpected validation error: %v", tc.name, err)
		}
	}
}
