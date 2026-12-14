// Package main — uji runtime_policy.go (TASK_46 T46.1).
package main

import (
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func validConfig() RuntimeToolsConfig {
	return RuntimeToolsConfig{
		Enabled: true,
		ModelAliases: []ModelAlias{
			{Alias: "qwen-05b", ModelName: "qwen2.5-0.5b-instruct", Revision: "abc123def456"},
			{Alias: "llama-135m", ModelName: "llama-135m-instruct", Revision: "rev.001"},
		},
		ToolPolicies: []ToolPolicy{
			{Name: "runtime_status", Enabled: true, AuthorizedRoles: []string{"operator"}},
			{Name: "list_approved_models", Enabled: true, AuthorizedRoles: []string{"operator", "viewer"}},
			{Name: "inspect_approved_model", Enabled: true, AuthorizedRoles: []string{"operator"}},
			{Name: "list_available_backends", Enabled: true, AuthorizedRoles: []string{"operator"}},
			{Name: "run_bounded_inference", Enabled: true, AuthorizedRoles: []string{"operator"},
				MaxInputBytes: 64 << 10, MaxOutputTokens: 512, MaxContextTokens: 4096},
		},
		Timeouts: TimeoutConfig{
			MCPRequestTimeout: 30 * time.Second,
			InferenceTimeout:  30 * time.Second,
		},
	}
}

func TestDefaultOffZeroConfig(t *testing.T) {
	policy, err := NewRuntimePolicy(RuntimeToolsConfig{})
	if err != nil {
		t.Fatalf("NewRuntimePolicy(zero config) should succeed when disabled: %v", err)
	}
	if policy.Enabled() {
		t.Fatal("zero config should be disabled by default")
	}
	aliases := policy.Aliases()
	if aliases != nil {
		t.Fatal("Aliases() should be nil when disabled")
	}
	if _, ok := policy.ModelAliasFor("anything"); ok {
		t.Fatal("ModelAliasFor() should return false when disabled")
	}
	if policy.ToolAllowed("runtime_status", nil) {
		t.Fatal("ToolAllowed() should default-deny when disabled")
	}
	status := policy.SafeStatus()
	if status["enabled"] != false {
		t.Fatal("SafeStatus enabled should be false for zero config")
	}
	if status["default_deny"] != true {
		t.Fatal("SafeStatus default_deny should be true")
	}
}

func TestDisabledWithAliasesRejected(t *testing.T) {
	cfg := RuntimeToolsConfig{
		Enabled:      false,
		ModelAliases: []ModelAlias{{Alias: "x", ModelName: "m", Revision: "r"}},
	}
	if _, err := NewRuntimePolicy(cfg); err == nil {
		t.Fatal("disabled config with aliases should be rejected")
	} else if !strings.Contains(err.Error(), "disabled") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestEnabledWithoutAllowlistRejected(t *testing.T) {
	cfg := RuntimeToolsConfig{
		Enabled: true,
		ToolPolicies: []ToolPolicy{
			{Name: "runtime_status", Enabled: true, AuthorizedRoles: []string{"operator"}},
		},
	}
	if _, err := NewRuntimePolicy(cfg); err == nil {
		t.Fatal("enabled config without model aliases should be rejected")
	}
}

func TestEnabledWithValidConfig(t *testing.T) {
	policy, err := NewRuntimePolicy(validConfig())
	if err != nil {
		t.Fatalf("NewRuntimePolicy(valid) should succeed: %v", err)
	}
	if !policy.Enabled() {
		t.Fatal("valid config should be enabled")
	}
	aliases := policy.Aliases()
	if len(aliases) != 2 {
		t.Fatalf("expected 2 aliases, got %d: %v", len(aliases), aliases)
	}
	if aliases[0] != "llama-135m" || aliases[1] != "qwen-05b" {
		t.Fatalf("aliases should be sorted: %v", aliases)
	}
	a, ok := policy.ModelAliasFor("qwen-05b")
	if !ok {
		t.Fatal("ModelAliasFor(qwen-05b) should succeed")
	}
	if a.ModelName != "qwen2.5-0.5b-instruct" || a.Revision != "abc123def456" {
		t.Fatalf("unexpected alias entry: %+v", a)
	}
	if _, ok := policy.ModelAliasFor("unknown"); ok {
		t.Fatal("ModelAliasFor(unknown) should fail without leaking")
	}
	if !policy.ToolAllowed("runtime_status", []string{"operator"}) {
		t.Fatal("ToolAllowed(runtime_status, operator) should succeed")
	}
	if policy.ToolAllowed("runtime_status", []string{"viewer"}) {
		t.Fatal("ToolAllowed(runtime_status, viewer) should fail (not authorized)")
	}
	if policy.ToolAllowed("unknown_tool", []string{"operator"}) {
		t.Fatal("ToolAllowed(unknown_tool) should fail")
	}
}

func TestDuplicateAliasRejected(t *testing.T) {
	cfg := validConfig()
	cfg.ModelAliases = append(cfg.ModelAliases, ModelAlias{Alias: "qwen-05b", ModelName: "other", Revision: "xyz"})
	if _, err := NewRuntimePolicy(cfg); err == nil {
		t.Fatal("duplicate alias should be rejected")
	}
}

func TestAliasSameAsModelNameRejected(t *testing.T) {
	cfg := validConfig()
	cfg.ModelAliases = []ModelAlias{{Alias: "mymodel", ModelName: "mymodel", Revision: "r1"}}
	if _, err := NewRuntimePolicy(cfg); err == nil {
		t.Fatal("alias same as model name should be rejected")
	}
}

func TestEmptyRevisionRejected(t *testing.T) {
	cfg := validConfig()
	cfg.ModelAliases = []ModelAlias{{Alias: "x", ModelName: "m", Revision: ""}}
	if _, err := NewRuntimePolicy(cfg); err == nil {
		t.Fatal("empty revision should be rejected")
	}
}

func TestInvalidAliasCharsRejected(t *testing.T) {
	cfg := validConfig()
	cfg.ModelAliases = []ModelAlias{{Alias: "Qwen-05B", ModelName: "m", Revision: "r1"}}
	if _, err := NewRuntimePolicy(cfg); err == nil {
		t.Fatal("uppercase alias should be rejected")
	}
	cfg.ModelAliases = []ModelAlias{{Alias: "qwen/05b", ModelName: "m", Revision: "r1"}}
	if _, err := NewRuntimePolicy(cfg); err == nil {
		t.Fatal("alias with slash should be rejected")
	}
	cfg.ModelAliases = []ModelAlias{{Alias: "qwen..05b", ModelName: "m", Revision: "r1"}}
	if _, err := NewRuntimePolicy(cfg); err == nil {
		t.Fatal("alias with dots should be rejected")
	}
}

func TestInvalidRevisionCharsRejected(t *testing.T) {
	cfg := validConfig()
	cfg.ModelAliases = []ModelAlias{{Alias: "x", ModelName: "m", Revision: "rev with spaces"}}
	if _, err := NewRuntimePolicy(cfg); err == nil {
		t.Fatal("revision with spaces should be rejected")
	}
	cfg.ModelAliases = []ModelAlias{{Alias: "x", ModelName: "m", Revision: "rev/with/slash"}}
	if _, err := NewRuntimePolicy(cfg); err == nil {
		t.Fatal("revision with slash should be rejected")
	}
	// Titik adalah valid dalam revisi.
	cfg.ModelAliases = []ModelAlias{{Alias: "x", ModelName: "m", Revision: "rev.001"}}
	if _, err := NewRuntimePolicy(cfg); err != nil {
		t.Fatalf("revision with dot should be valid: %v", err)
	}
}

func TestDuplicateModelRevisionBindingRejected(t *testing.T) {
	cfg := validConfig()
	cfg.ModelAliases = []ModelAlias{
		{Alias: "a1", ModelName: "m", Revision: "r1"},
		{Alias: "a2", ModelName: "m", Revision: "r1"},
	}
	if _, err := NewRuntimePolicy(cfg); err == nil {
		t.Fatal("duplicate model@revision binding should be rejected")
	}
}

func TestToolPolicyEnabledWithoutRolesRejected(t *testing.T) {
	cfg := validConfig()
	cfg.ToolPolicies = []ToolPolicy{{Name: "runtime_status", Enabled: true}}
	if _, err := NewRuntimePolicy(cfg); err == nil {
		t.Fatal("enabled tool without authorized roles should be rejected")
	}
}

func TestUnknownToolPolicyRejected(t *testing.T) {
	cfg := validConfig()
	cfg.ToolPolicies = []ToolPolicy{{Name: "runtime_status", Enabled: true, AuthorizedRoles: []string{"op"}},
		{Name: "nonexistent_tool", Enabled: true, AuthorizedRoles: []string{"op"}}}
	if _, err := NewRuntimePolicy(cfg); err == nil {
		t.Fatal("unknown tool policy should be rejected")
	}
}

func TestDuplicateToolPolicyRejected(t *testing.T) {
	cfg := validConfig()
	cfg.ToolPolicies = []ToolPolicy{
		{Name: "runtime_status", Enabled: true, AuthorizedRoles: []string{"op"}},
		{Name: "runtime_status", Enabled: true, AuthorizedRoles: []string{"op"}},
	}
	if _, err := NewRuntimePolicy(cfg); err == nil {
		t.Fatal("duplicate tool policy should be rejected")
	}
}

func TestInferenceTimeoutExceedsMCPTimeoutRejected(t *testing.T) {
	cfg := validConfig()
	cfg.Timeouts = TimeoutConfig{MCPRequestTimeout: 10 * time.Second, InferenceTimeout: 60 * time.Second}
	if _, err := NewRuntimePolicy(cfg); err == nil {
		t.Fatal("inference_timeout > mcp_request_timeout should be rejected")
	}
	if err := cfg.Validate(); err == nil || !strings.Contains(err.Error(), "inference_timeout") {
		t.Fatalf("expected inference_timeout error, got: %v", err)
	}
}

func TestNegativeLimitsRejected(t *testing.T) {
	// withDefaults diisi terlebih dahulu, lalu field target diubah sebelum
	// Validate dipanggil langsung (bypass NewRuntimePolicy yang menyisihkan
	// nilai default).
	d := validConfig().withDefaults()
	d.Concurrency.MaxInFlight = 0
	if err := d.Validate(); err == nil || !strings.Contains(err.Error(), "max_in_flight") {
		t.Fatalf("expected max_in_flight error, got: %v", err)
	}
	d = validConfig().withDefaults()
	d.Concurrency.MaxQueueDepth = -1
	if err := d.Validate(); err == nil || !strings.Contains(err.Error(), "max_queue_depth") {
		t.Fatalf("expected max_queue_depth error, got: %v", err)
	}
	d = validConfig().withDefaults()
	d.Quotas.MaxTotalConcurrentCalls = -1
	if err := d.Validate(); err == nil || !strings.Contains(err.Error(), "max_total_concurrent_calls") {
		t.Fatalf("expected max_total_concurrent_calls error, got: %v", err)
	}
	d = validConfig().withDefaults()
	d.Quotas.MaxConcurrentCallsPerCaller = -1
	if err := d.Validate(); err == nil || !strings.Contains(err.Error(), "max_concurrent_calls_per_caller") {
		t.Fatalf("expected max_concurrent_calls_per_caller error, got: %v", err)
	}
}

func TestSafeStatusNoSecretsOrPaths(t *testing.T) {
	policy, _ := NewRuntimePolicy(validConfig())
	status := policy.SafeStatus()
	raw := mustJSON(status)
	if strings.Contains(raw, "token") || strings.Contains(raw, "secret") || strings.Contains(raw, "password") {
		t.Fatal("SafeStatus should not leak secrets")
	}
	if strings.Contains(raw, "/") {
		t.Fatal("SafeStatus should not leak filesystem paths")
	}
	// Pastikan semua kunci yang diharapkan ada.
	for _, key := range []string{"enabled", "default_deny", "model_aliases", "tools", "timeouts", "concurrency", "retention"} {
		if _, ok := status[key]; !ok {
			t.Fatalf("SafeStatus missing key %q", key)
		}
	}
}

func TestWithDefaultsFillsMissing(t *testing.T) {
	cfg := RuntimeToolsConfig{Enabled: true,
		ModelAliases: []ModelAlias{{Alias: "a", ModelName: "m", Revision: "r"}},
		ToolPolicies: []ToolPolicy{{Name: "runtime_status", Enabled: true, AuthorizedRoles: []string{"op"}}},
	}
	d := cfg.withDefaults()
	if d.Timeouts.MCPRequestTimeout != DefaultRequestTimeout {
		t.Fatalf("expected default MCPRequestTimeout %v, got %v", DefaultRequestTimeout, d.Timeouts.MCPRequestTimeout)
	}
	if d.Timeouts.InferenceTimeout != DefaultInferenceTimeout {
		t.Fatalf("expected default InferenceTimeout %v, got %v", DefaultInferenceTimeout, d.Timeouts.InferenceTimeout)
	}
	if d.Concurrency.MaxInFlight != DefaultMaxConcurrentCalls {
		t.Fatalf("expected default MaxInFlight %d, got %d", DefaultMaxConcurrentCalls, d.Concurrency.MaxInFlight)
	}
	// withDefaults tidak mengisi default tool policies; jumlah tetap sesuai input.
	if len(d.ToolPolicies) != 1 {
		t.Fatalf("expected 1 tool policy (unchanged), got %d", len(d.ToolPolicies))
	}
	if d.ToolPolicies[0].Name != "runtime_status" {
		t.Fatalf("expected runtime_status policy, got %q", d.ToolPolicies[0].Name)
	}
}

func TestValidateReturnsErrInvalidArgument(t *testing.T) {
	cfg := RuntimeToolsConfig{Enabled: true} // no aliases -> incomplete
	if err := cfg.Validate(); err == nil || !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Validate should return ErrInvalidArgument for incomplete enabled config, got: %v", err)
	}
}

func TestValidateDisabledSkipsStrict(t *testing.T) {
	cfg := RuntimeToolsConfig{Enabled: false}
	if err := cfg.Validate(); err != nil {
		t.Fatalf("Validate(disabled, empty) should succeed: %v", err)
	}
}

func TestCallerIdentityTrustedHeaderValidation(t *testing.T) {
	cfg := validConfig()
	cfg.CallerIdentity.TrustedHeader = "X-Caller-Id"
	if _, err := NewRuntimePolicy(cfg); err != nil {
		t.Fatalf("valid trusted header should be accepted: %v", err)
	}
	cfg = validConfig()
	cfg.CallerIdentity.TrustedHeader = "authorization"
	if _, err := NewRuntimePolicy(cfg); err == nil {
		t.Fatal("trusted header Authorization should be rejected")
	}
	cfg = validConfig()
	cfg.CallerIdentity.TrustedHeader = "Bad Header!"
	if _, err := NewRuntimePolicy(cfg); err == nil {
		t.Fatal("invalid header name should be rejected")
	}
}

func TestModelAliasForDoesNotLeakUnknown(t *testing.T) {
	policy, _ := NewRuntimePolicy(validConfig())
	// Memanggil dua kali untuk alias yang sama tidak boleh berbeda (deterministik).
	a1, ok1 := policy.ModelAliasFor("qwen-05b")
	a2, ok2 := policy.ModelAliasFor("qwen-05b")
	if !ok1 || !ok2 || a1 != a2 {
		t.Fatal("ModelAliasFor should be deterministic")
	}
	// Alias tidak dikenal harus mengembalikan false, bukan error yang membedakan.
	if _, ok := policy.ModelAliasFor(""); ok {
		t.Fatal("empty alias should not match")
	}
}

func TestCancelPropagationConstant(t *testing.T) {
	if CancelPropagation == "" {
		t.Fatal("CancelPropagation constant must not be empty")
	}
	if !strings.Contains(CancelPropagation, "context.WithTimeout") {
		t.Fatal("CancelPropagation should mention context.WithTimeout")
	}
	if !strings.Contains(CancelPropagation, "backend.Infer(ctx)") {
		t.Fatal("CancelPropagation should mention backend.Infer(ctx)")
	}
	if strings.Contains(CancelPropagation, "async") {
		t.Fatal("CancelPropagation should not claim async result registry in this tranche")
	}
}
