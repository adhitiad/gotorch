// Package main — uji regresi hasil review pasca-T46.6: guard descriptor nil
// pada backend, penolakan identitas pemanggil saat fitur disabled, decoder
// ketat untuk field durasi bersarang, dan instruksi discover yang
// mencerminkan status alat runtime.
package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/inference"
)

// nilDescriptorModel mengembalikan descriptor nil untuk membuktikan Validate
// tidak panik pada kontrak LoadedModel yang tidak lengkap.
type nilDescriptorModel struct{ fakeLoadedModel }

func (nilDescriptorModel) Descriptor() *inference.ModelDescriptor { return nil }

func TestBackendValidateNilDescriptorReturnsError(t *testing.T) {
	backend := &ggufTextBackend{
		model: nilDescriptorModel{},
		generate: func(_ context.Context, prompt string, maxOutputTokens int) (*inference.TextResult, error) {
			return &inference.TextResult{Text: prompt}, nil
		},
	}
	if err := backend.Validate(context.Background()); err == nil {
		t.Fatal("nil descriptor must fail validation, not panic")
	}
}

func TestDisabledConfigWithCallerIdentityRejected(t *testing.T) {
	config := authTestConfig()
	config.Enabled = false
	withAuthPrincipals(&config)
	if _, err := NewRuntimePolicy(config); err == nil {
		t.Fatal("disabled config with principals must be rejected")
	}
	config = authTestConfig()
	config.Enabled = false
	config.CallerIdentity.TrustedHeader = "X-Caller-Id"
	if _, err := NewRuntimePolicy(config); err == nil {
		t.Fatal("disabled config with trusted header must be rejected")
	}
	config = authTestConfig()
	withAuthPrincipals(&config)
	if _, err := NewRuntimePolicy(config); err != nil {
		t.Fatalf("enabled config with principals must be accepted: %v", err)
	}
}

func TestStrictNestedDurationConfigRejected(t *testing.T) {
	dir := t.TempDir()
	for name, body := range map[string]string{
		"timeouts":  `{"enabled":true,"timeouts":{"mcp_request_timeout":"30s","bogus":1}}`,
		"retention": `{"enabled":true,"retention":{"ttl":"10m","bogus":1}}`,
	} {
		path := filepath.Join(dir, name+".json")
		if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, _, err := loadRuntimeTools(path, ""); err == nil {
			t.Fatalf("unknown field inside %s must be rejected", name)
		}
	}
}

func TestDiscoverInstructionsReflectRuntimePolicy(t *testing.T) {
	disabled := NewServer(testCatalog(t))
	resp := callRPC(t, disabled, modernRequest(`"d9"`, "server/discover", modernProtocol, `{}`))
	var result struct {
		Instructions string `json:"instructions"`
	}
	if err := json.Unmarshal(resp.Result, &result); err != nil {
		t.Fatal(err)
	}
	if result.Instructions != modernInstructions {
		t.Fatalf("disabled server instructions must stay doc-only, got %q", result.Instructions)
	}
	enabled := runtimeTestServer(t)
	resp = callRPC(t, enabled, modernRequest(`"d9"`, "server/discover", modernProtocol, `{}`))
	if err := json.Unmarshal(resp.Result, &result); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(result.Instructions, "runtime inspection") {
		t.Fatalf("enabled server instructions must mention runtime tools, got %q", result.Instructions)
	}
}
