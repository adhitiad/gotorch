// Package main — uji runtime_tools.go dan runtime_source*.go (TASK_46 T46.2).
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/registry"
)

func runtimeTestRegistry(t *testing.T) *registry.Registry {
	t.Helper()
	reg := registry.NewRegistry()
	entries := []registry.Entry{
		{Name: "qwen-a", Version: "1.0.0", Directory: "models/qwen-a", Description: "Qwen test model",
			Revision: "abc123", Architecture: "llama", Tokenizer: "byte-bpe", DType: "float32",
			ArtifactFormat: "gguf", Metadata: map[string]string{"quantization": "q4_0"}},
		{Name: "hidden-model", Version: "1.0.0", Directory: "models/hidden", Description: "Not allowlisted",
			Revision: "secret1", Architecture: "llama", Tokenizer: "byte-bpe", DType: "float32",
			ArtifactFormat: "gguf"},
	}
	for _, entry := range entries {
		if err := reg.Add(entry); err != nil {
			t.Fatalf("registry Add %q: %v", entry.Name, err)
		}
	}
	return reg
}

func runtimeTestPolicy(t *testing.T) *RuntimePolicy {
	t.Helper()
	policy, err := NewRuntimePolicy(RuntimeToolsConfig{
		Enabled: true,
		ModelAliases: []ModelAlias{
			{Alias: "qwen-05b", ModelName: "qwen-a", Revision: "abc123"},
			{Alias: "ghost-1", ModelName: "ghost-model", Revision: "rev-ghost"},
		},
		ToolPolicies: []ToolPolicy{
			{Name: "runtime_status", Enabled: true, AuthorizedRoles: []string{"operator"}},
			{Name: "list_approved_models", Enabled: true, AuthorizedRoles: []string{"operator"}},
			{Name: "inspect_approved_model", Enabled: true, AuthorizedRoles: []string{"operator"}},
			{Name: "list_available_backends", Enabled: true, AuthorizedRoles: []string{"operator"}},
			{Name: "run_bounded_inference", Enabled: true, AuthorizedRoles: []string{"operator"}},
		},
		Timeouts: TimeoutConfig{MCPRequestTimeout: 30 * time.Second, InferenceTimeout: 30 * time.Second},
	})
	if err != nil {
		t.Fatalf("NewRuntimePolicy: %v", err)
	}
	return policy
}

func runtimeTestServer(t *testing.T) *Server {
	t.Helper()
	policy := runtimeTestPolicy(t)
	source := &RegistryRuntimeSource{Policy: policy, Registry: runtimeTestRegistry(t), BackendsFn: defaultAdapterBackends}
	return NewServerWithRuntimePolicy(testCatalog(t), policy, source)
}

func operatorCtx() context.Context {
	return withRuntimeCaller(context.Background(), RuntimeCaller{Principal: "op-1", Roles: []string{"operator"}, Authenticated: true})
}

func callRuntimeRPC(t *testing.T, server *Server, ctx context.Context, request string) rpcTestResponse {
	t.Helper()
	reply, err := server.handleMessage(ctx, []byte(request))
	if err != nil {
		t.Fatalf("handleMessage: %v", err)
	}
	if reply == nil {
		t.Fatal("expected response, got nil")
	}
	var parsed rpcTestResponse
	if err := json.Unmarshal(reply.body, &parsed); err != nil {
		t.Fatalf("unmarshal response: %v (%s)", err, reply.body)
	}
	return parsed
}

func modernToolsListNames(t *testing.T, server *Server, ctx context.Context) []string {
	t.Helper()
	resp := callRuntimeRPC(t, server, ctx, modernRequest(`"l1"`, "tools/list", modernProtocol, `{}`))
	var result struct {
		Tools []struct {
			Name string `json:"name"`
		} `json:"tools"`
	}
	if err := json.Unmarshal(resp.Result, &result); err != nil {
		t.Fatalf("unmarshal tools/list: %v", err)
	}
	names := make([]string, 0, len(result.Tools))
	for _, tool := range result.Tools {
		names = append(names, tool.Name)
	}
	return names
}

func modernToolCall(t *testing.T, server *Server, ctx context.Context, name, args string) (string, bool) {
	t.Helper()
	request := fmt.Sprintf(
		`{"jsonrpc":"2.0","id":"r1","method":"tools/call","params":{"_meta":{%q:%q,%q:{}},"name":%q,"arguments":%s}}`,
		metaProtocolVersionKey, modernProtocol, metaClientCapabilitiesKey, name, args)
	resp := callRuntimeRPC(t, server, ctx, request)
	var result struct {
		Content []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"content"`
		IsError bool `json:"isError"`
	}
	if err := json.Unmarshal(resp.Result, &result); err != nil {
		t.Fatalf("unmarshal tools/call result for %q: %v (%s)", name, err, resp.Result)
	}
	if len(result.Content) == 0 {
		t.Fatalf("tools/call %q returned no content", name)
	}
	return result.Content[0].Text, result.IsError
}

func containsName(names []string, want string) bool {
	for _, n := range names {
		if n == want {
			return true
		}
	}
	return false
}

func TestRuntimeToolsNotAdvertisedWhenDisabled(t *testing.T) {
	server := NewServer(testCatalog(t))
	names := modernToolsListNames(t, server, operatorCtx())
	if len(names) != 5 {
		t.Fatalf("disabled server must advertise only 5 doc tools, got %v", names)
	}
	for _, runtimeTool := range []string{"runtime_status", "list_approved_models", "inspect_approved_model", "list_available_backends"} {
		if containsName(names, runtimeTool) {
			t.Fatalf("disabled server advertised %q", runtimeTool)
		}
	}
	text, isError := modernToolCall(t, server, operatorCtx(), "runtime_status", `{}`)
	if !isError || text != runtimeToolDeniedMessage {
		t.Fatalf("disabled runtime_status call = (%q, %v), want denied", text, isError)
	}
}

func TestRuntimeToolsAdvertisedModernOnly(t *testing.T) {
	server := runtimeTestServer(t)
	names := modernToolsListNames(t, server, operatorCtx())
	// Keanggotaan (bukan hitungan persis): alat observability TASK_47 yang
	// paralel dapat bertambah tanpa mematahkan kontrak T46.2 ini.
	for _, want := range []string{"list_packages", "get_package_docs", "search_docs", "list_skills", "get_skill",
		"runtime_status", "list_approved_models", "inspect_approved_model", "list_available_backends"} {
		if !containsName(names, want) {
			t.Fatalf("enabled server must advertise %q (T46), got %v", want, names)
		}
	}
	for _, absent := range []string{"run_bounded_inference", "get_inference_result"} {
		if containsName(names, absent) {
			t.Fatalf("T46.2 must not advertise %q", absent)
		}
	}
	legacyResp := callRuntimeRPC(t, server, context.Background(), `{"jsonrpc":"2.0","id":3,"method":"tools/list"}`)
	var legacyResult struct {
		Tools []struct {
			Name string `json:"name"`
		} `json:"tools"`
	}
	if err := json.Unmarshal(legacyResp.Result, &legacyResult); err != nil {
		t.Fatal(err)
	}
	legacyNames := make([]string, 0, len(legacyResult.Tools))
	for _, tool := range legacyResult.Tools {
		legacyNames = append(legacyNames, tool.Name)
	}
	for _, want := range []string{"list_packages", "get_package_docs", "search_docs", "list_skills", "get_skill"} {
		if !containsName(legacyNames, want) {
			t.Fatalf("legacy tools/list must keep doc tool %q, got %v", want, legacyNames)
		}
	}
	for _, absent := range []string{"runtime_status", "list_approved_models", "inspect_approved_model", "list_available_backends", "run_bounded_inference"} {
		if containsName(legacyNames, absent) {
			t.Fatalf("legacy tools/list must not advertise T46 runtime tool %q: %v", absent, legacyNames)
		}
	}
}

func TestListApprovedModelsOnlyAllowlisted(t *testing.T) {
	server := runtimeTestServer(t)
	text, isError := modernToolCall(t, server, operatorCtx(), "list_approved_models", `{}`)
	if isError {
		t.Fatalf("list_approved_models failed: %s", text)
	}
	var models []ApprovedModelInfo
	if err := json.Unmarshal([]byte(text), &models); err != nil {
		t.Fatalf("decode models: %v", err)
	}
	if len(models) != 2 || models[0].Alias != "ghost-1" || models[1].Alias != "qwen-05b" {
		t.Fatalf("models must be allowlisted and sorted by alias, got %+v", models)
	}
	qwen := models[1]
	if !qwen.Available || qwen.Architecture != "llama" || qwen.Tokenizer != "byte-bpe" ||
		qwen.DType != "float32" || qwen.ArtifactFormat != "gguf" || qwen.Quantization != "q4_0" {
		t.Fatalf("unexpected qwen metadata: %+v", qwen)
	}
	if qwen.EvidenceLevel != evidenceMetadataOnly || qwen.ExecutionSupported || qwen.RuntimeReady {
		t.Fatalf("registry metadata must not claim execution: %+v", qwen)
	}
	if models[0].Available {
		t.Fatalf("ghost alias has no registry entry and must be unavailable: %+v", models[0])
	}
	if strings.Contains(text, "hidden-model") || strings.Contains(text, "models/") {
		t.Fatalf("list must omit non-allowlisted models and paths: %s", text)
	}
}

func TestInspectApprovedModel(t *testing.T) {
	server := runtimeTestServer(t)
	text, isError := modernToolCall(t, server, operatorCtx(), "inspect_approved_model", `{"alias":"qwen-05b"}`)
	if isError {
		t.Fatalf("inspect qwen-05b failed: %s", text)
	}
	var info ApprovedModelInfo
	if err := json.Unmarshal([]byte(text), &info); err != nil {
		t.Fatal(err)
	}
	if info.Alias != "qwen-05b" || info.ModelName != "qwen-a" || info.Revision != "abc123" || !info.Available {
		t.Fatalf("unexpected inspected model: %+v", info)
	}
	text, isError = modernToolCall(t, server, operatorCtx(), "inspect_approved_model", `{"alias":"ghost-1"}`)
	if isError {
		t.Fatalf("inspect allowlisted-but-unprovisioned alias must succeed with unavailable info: %s", text)
	}
	var ghost ApprovedModelInfo
	if err := json.Unmarshal([]byte(text), &ghost); err != nil {
		t.Fatal(err)
	}
	if ghost.Available || ghost.FallbackReason == "" {
		t.Fatalf("ghost alias must report unavailable with reason: %+v", ghost)
	}
}

func TestInspectDeniedWithoutOracleLeak(t *testing.T) {
	server := runtimeTestServer(t)
	viewerCtx := withRuntimeCaller(context.Background(), RuntimeCaller{Principal: "v-1", Roles: []string{"viewer"}, Authenticated: true})
	cases := []struct {
		name string
		ctx  context.Context
		args string
	}{
		{"unknown alias", operatorCtx(), `{"alias":"nope-1"}`},
		{"registered but not allowlisted", operatorCtx(), `{"alias":"hidden-model"}`},
		{"known alias wrong role", viewerCtx, `{"alias":"qwen-05b"}`},
		{"known alias no caller", context.Background(), `{"alias":"qwen-05b"}`},
	}
	for _, tc := range cases {
		text, isError := modernToolCall(t, server, tc.ctx, "inspect_approved_model", tc.args)
		if !isError || text != runtimeToolDeniedMessage {
			t.Fatalf("%s: got (%q, %v), want identical generic denial", tc.name, text, isError)
		}
	}
}

func TestInspectTraversalAliasDenied(t *testing.T) {
	server := runtimeTestServer(t)
	for _, alias := range []string{"../etc/passwd", "a/b", `a\b`, "http://evil/x", "Qwen-05B", strings.Repeat("a", MaxAliasBytes+1)} {
		args, _ := json.Marshal(map[string]string{"alias": alias})
		text, isError := modernToolCall(t, server, operatorCtx(), "inspect_approved_model", string(args))
		if !isError || text != runtimeToolDeniedMessage {
			t.Fatalf("alias %q: got (%q, %v), want generic denial", alias, text, isError)
		}
	}
}

func TestRuntimeStatusDegradedUnavailAndInferenceGate(t *testing.T) {
	server := runtimeTestServer(t)
	text, isError := modernToolCall(t, server, operatorCtx(), "runtime_status", `{}`)
	if isError {
		t.Fatalf("runtime_status failed: %s", text)
	}
	var status RuntimeStatusInfo
	if err := json.Unmarshal([]byte(text), &status); err != nil {
		t.Fatal(err)
	}
	if status.State != runtimeStateDegraded || !status.PolicyEnabled || !status.DefaultDeny ||
		status.ApprovedModels != 2 || status.AvailableModels != 1 || status.ReadyModels != 0 {
		t.Fatalf("unexpected degraded status: %+v", status)
	}
	if status.InferenceAvailable {
		t.Fatal("inspection surface must never claim inference availability (T46.3 gate)")
	}
	policy := runtimeTestPolicy(t)
	emptySource := &RegistryRuntimeSource{Policy: policy, BackendsFn: func() []BackendInfo { return nil }}
	unavailable := NewServerWithRuntimePolicy(testCatalog(t), policy, emptySource)
	text, _ = modernToolCall(t, unavailable, operatorCtx(), "runtime_status", `{}`)
	var emptyStatus RuntimeStatusInfo
	if err := json.Unmarshal([]byte(text), &emptyStatus); err != nil {
		t.Fatal(err)
	}
	if emptyStatus.State != runtimeStateUnavailable {
		t.Fatalf("source without registry entries must be unavailable, got %+v", emptyStatus)
	}
}

func TestListAvailableBackendsRegisteredNotExecution(t *testing.T) {
	server := runtimeTestServer(t)
	text, isError := modernToolCall(t, server, operatorCtx(), "list_available_backends", `{}`)
	if isError {
		t.Fatalf("list_available_backends failed: %s", text)
	}
	var backends []BackendInfo
	if err := json.Unmarshal([]byte(text), &backends); err != nil {
		t.Fatal(err)
	}
	if len(backends) == 0 {
		t.Fatal("default adapter registry must report registered adapters")
	}
	for _, b := range backends {
		if !b.Registered || b.ExecutionSupported || b.EvidenceLevel != evidenceAdapterStatus || b.FallbackReason == "" {
			t.Fatalf("adapter registration must not claim execution: %+v", b)
		}
	}
}

func TestRuntimeToolsRejectUnknownArgsAndUnauthenticated(t *testing.T) {
	server := runtimeTestServer(t)
	text, isError := modernToolCall(t, server, operatorCtx(), "list_approved_models", `{"bogus":1}`)
	if !isError || !strings.Contains(text, "invalid arguments") {
		t.Fatalf("unknown arg field must be rejected: (%q, %v)", text, isError)
	}
	text, isError = modernToolCall(t, server, operatorCtx(), "inspect_approved_model", `{"alias":"qwen-05b","path":"/etc/passwd"}`)
	if !isError {
		t.Fatalf("path argument must be rejected by strict schema, got success: %s", text)
	}
	unauthenticated := withRuntimeCaller(context.Background(), RuntimeCaller{Principal: "x", Roles: []string{"operator"}, Authenticated: false})
	text, isError = modernToolCall(t, server, unauthenticated, "runtime_status", `{}`)
	if !isError || text != runtimeToolDeniedMessage {
		t.Fatalf("unauthenticated caller must be denied: (%q, %v)", text, isError)
	}
}

func TestRunBoundedInferenceDeniedWithoutLoadedModels(t *testing.T) {
	server := runtimeTestServer(t)
	text, isError := modernToolCall(t, server, operatorCtx(), "run_bounded_inference", `{"alias":"qwen-05b","prompt":"hi"}`)
	if !isError {
		t.Fatalf("run_bounded_inference must be denied when no model is loaded, got success: %s", text)
	}
}

func TestDocToolsStillWorkWithRuntimeServer(t *testing.T) {
	server := runtimeTestServer(t)
	text, isError := modernToolCall(t, server, context.Background(), "list_packages", `{}`)
	if isError || !strings.Contains(text, "storage") {
		t.Fatalf("doc tools must keep working on runtime-enabled server: (%q, %v)", text, isError)
	}
}

// Uji batas inventaris dan pemuatan berkas ada di runtime_tools_load_test.go.
