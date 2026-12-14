// Package main — uji batas inventaris runtime dan pemuatan konfigurasi
// (TASK_46 T46.2). Helper server/policy bersama ada di runtime_tools_test.go.
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/registry"
)

type stubRuntimeSource struct{ models []ApprovedModelInfo }

func (s stubRuntimeSource) ApprovedModels() []ApprovedModelInfo { return s.models }

func (s stubRuntimeSource) ApprovedModel(alias string) (ApprovedModelInfo, bool) {
	for _, m := range s.models {
		if m.Alias == alias {
			return m, true
		}
	}
	return ApprovedModelInfo{}, false
}

func (s stubRuntimeSource) Backends() []BackendInfo { return nil }

func (s stubRuntimeSource) Status() RuntimeStatusInfo {
	return RuntimeStatusInfo{State: runtimeStateDegraded}
}

func TestRuntimeListBoundedAndStringTruncation(t *testing.T) {
	models := make([]ApprovedModelInfo, maxListedModels+44)
	for i := range models {
		models[i] = ApprovedModelInfo{Alias: fmt.Sprintf("m-%03d", i), ModelName: "m", Revision: "r"}
	}
	policy := runtimeTestPolicy(t)
	server := NewServerWithRuntimePolicy(testCatalog(t), policy, stubRuntimeSource{models: models})
	text, isError := modernToolCall(t, server, operatorCtx(), "list_approved_models", `{}`)
	if isError {
		t.Fatalf("bounded list failed: %s", text)
	}
	var listed []ApprovedModelInfo
	if err := json.Unmarshal([]byte(text), &listed); err != nil {
		t.Fatal(err)
	}
	if len(listed) != maxListedModels {
		t.Fatalf("list must be capped at %d, got %d", maxListedModels, len(listed))
	}
	long := boundRuntimeString(strings.Repeat("é", 200), 100)
	if len(long) > 100 {
		t.Fatalf("boundRuntimeString exceeded byte bound: %d bytes", len(long))
	}
}

func TestLoadRuntimeToolsFromFiles(t *testing.T) {
	dir := t.TempDir()
	registryPath := filepath.Join(dir, "models.json")
	if err := registry.WriteFile(registryPath, runtimeTestRegistry(t), registry.DefaultLimits()); err != nil {
		t.Fatal(err)
	}
	configPath := filepath.Join(dir, "runtime.json")
	configJSON := `{
  "enabled": true,
  "model_aliases": [
    {"alias": "qwen-05b", "model_name": "qwen-a", "revision": "abc123"}
  ],
  "tool_policies": [
    {"name": "runtime_status", "enabled": true, "authorized_roles": ["operator"]}
  ],
  "timeouts": {"mcp_request_timeout": "45s", "inference_timeout": "45s"}
}`
	if err := os.WriteFile(configPath, []byte(configJSON), 0o600); err != nil {
		t.Fatal(err)
	}
	policy, source, err := loadRuntimeTools(configPath, registryPath)
	if err != nil {
		t.Fatalf("loadRuntimeTools: %v", err)
	}
	if !policy.Enabled() || policy.Config().Timeouts.MCPRequestTimeout != 45*time.Second {
		t.Fatalf("unexpected loaded policy: %+v", policy.Config().Timeouts)
	}
	models := source.ApprovedModels()
	if len(models) != 1 || !models[0].Available {
		t.Fatalf("loaded source must resolve qwen-a from registry file: %+v", models)
	}
	badPath := filepath.Join(dir, "bad.json")
	if err := os.WriteFile(badPath, []byte(`{"enabled":true}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, _, err := loadRuntimeTools(badPath, ""); err == nil {
		t.Fatal("incomplete enabled config file must fail closed")
	}
	if err := os.WriteFile(badPath, []byte(`{"enabled":false,"bogus":1}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, _, err := loadRuntimeTools(badPath, ""); err == nil {
		t.Fatal("unknown config field must be rejected")
	}
}
