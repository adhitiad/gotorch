// Package main — runtime_policy_validate.go berisi validasi startup dan helper
// untuk konfigurasi kebijakan runtime MCP (TASK_46 T46.1). Semua validasi
// dijalankan oleh NewRuntimePolicy sebelum kebijakan diterbitkan; konfigurasi
// yang tidak aman atau tidak lengkap mencegah alat runtime tersedia.
package main

import (
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// withDefaults mengisi nilai default untuk field yang belum diatur.
func (c RuntimeToolsConfig) withDefaults() RuntimeToolsConfig {
	cp := c
	if cp.Timeouts.MCPRequestTimeout <= 0 {
		cp.Timeouts.MCPRequestTimeout = DefaultRequestTimeout
	}
	if cp.Timeouts.InferenceTimeout <= 0 {
		cp.Timeouts.InferenceTimeout = DefaultInferenceTimeout
	}
	if cp.Concurrency.MaxInFlight <= 0 {
		cp.Concurrency.MaxInFlight = DefaultMaxConcurrentCalls
	}
	if cp.Concurrency.MaxQueueDepth < 0 {
		cp.Concurrency.MaxQueueDepth = DefaultMaxQueueDepth
	}
	if cp.Quotas.MaxConcurrentCallsPerCaller < 0 {
		cp.Quotas.MaxConcurrentCallsPerCaller = DefaultMaxConcurrentCalls
	}
	if cp.Quotas.MaxTotalConcurrentCalls < 0 {
		cp.Quotas.MaxTotalConcurrentCalls = DefaultMaxConcurrentCalls * 4
	}
	if cp.Retention.TTL <= 0 {
		cp.Retention.TTL = DefaultRetentionTTL
	}
	if cp.Retention.MaxRetainedResults <= 0 {
		cp.Retention.MaxRetainedResults = 1000
	}
	// Default tool policies tidak diisi di sini. Saat Enabled=true dan
	// ToolPolicies kosong, semua alat dianggap default-disable (valid).
	// Default policies hanya diterapkan oleh caller saat mengekspos alat
	// (T46.2), bukan pada konfigurasi mentah.
	return cp
}

// Validate memeriksa konfigurasi runtime tools. Konfigurasi yang tidak aman
// atau tidak lengkap mengembalikan error dan mencegah alat runtime tersedia
// (acceptance T46.1).
func (c RuntimeToolsConfig) Validate() error {
	if !c.Enabled {
		// Fitur disabled: konfigurasi tidak perlu divalidasi sepenuhnya,
		// tetapi jika ada alias/policy yang diatur sambil disabled, tetap
		// periksa bentuk dasar agar tidak ada konfigurasi jahat yang tersimpan.
		if len(c.ModelAliases) > 0 || len(c.ToolPolicies) > 0 || len(c.SLODefinitions) > 0 ||
			len(c.CallerIdentity.Principals) > 0 || c.CallerIdentity.TrustedHeader != "" {
			return fmt.Errorf("%w: runtime tools disabled but model aliases, tool policies, SLO definitions, or caller identity configured; enable explicitly before configuring", errs.ErrInvalidArgument)
		}
		return nil
	}

	// Fitur enabled: semua bagian wajib divalidasi ketat.
	if len(c.ModelAliases) == 0 {
		return fmt.Errorf("%w: runtime tools enabled but no model aliases configured; incomplete configuration", errs.ErrInvalidArgument)
	}
	if err := c.validateModelAliases(); err != nil {
		return err
	}
	if err := c.validateToolPolicies(); err != nil {
		return err
	}
	if err := c.validateCallerIdentity(); err != nil {
		return err
	}
	if err := c.validateQuotas(); err != nil {
		return err
	}
	if err := c.validateTimeouts(); err != nil {
		return err
	}
	if err := c.validateConcurrency(); err != nil {
		return err
	}
	if err := c.validateRetention(); err != nil {
		return err
	}
	if err := c.validateSLODefinitions(); err != nil {
		return err
	}
	return nil
}

// validateSLODefinitions memeriksa definisi SLO deployment: jumlah
// terbatas, setiap definisi lolos validasi kontrak TASK_21, nama unik.
// Pesan error memakai indeks posisi, bukan isi definisi dari berkas
// konfigurasi operator.
func (c RuntimeToolsConfig) validateSLODefinitions() error {
	if len(c.SLODefinitions) > MaxSLODefinitions {
		return fmt.Errorf("%w: slo_definitions exceeds %d definitions", errs.ErrInvalidArgument, MaxSLODefinitions)
	}
	seen := make(map[string]struct{}, len(c.SLODefinitions))
	for i, def := range c.SLODefinitions {
		if err := def.Validate(); err != nil {
			return fmt.Errorf("slo_definitions %d: %w", i, err)
		}
		if _, dup := seen[def.Name]; dup {
			return fmt.Errorf("%w: duplicate SLO definition name at position %d", errs.ErrInvalidArgument, i)
		}
		seen[def.Name] = struct{}{}
	}
	return nil
}

// validateModelAliases memeriksa sintaks alias, keunikan, dan identitas revisi.
func (c RuntimeToolsConfig) validateModelAliases() error {
	seenAlias := make(map[string]struct{}, len(c.ModelAliases))
	seenModelRevision := make(map[string]struct{}, len(c.ModelAliases))
	for i, alias := range c.ModelAliases {
		if strings.TrimSpace(alias.Alias) == "" {
			return fmt.Errorf("%w: model alias %d: alias is required", errs.ErrInvalidArgument, i)
		}
		if len(alias.Alias) > MaxAliasBytes {
			return fmt.Errorf("%w: model alias %q exceeds %d bytes", errs.ErrInvalidArgument, alias.Alias, MaxAliasBytes)
		}
		if !isValidAliasSlug(alias.Alias) {
			return fmt.Errorf("%w: model alias %q contains unsupported characters (want lowercase alphanumeric, dash, underscore)", errs.ErrInvalidArgument, alias.Alias)
		}
		if _, dup := seenAlias[alias.Alias]; dup {
			return fmt.Errorf("%w: duplicate model alias %q", errs.ErrInvalidArgument, alias.Alias)
		}
		seenAlias[alias.Alias] = struct{}{}

		if strings.TrimSpace(alias.ModelName) == "" {
			return fmt.Errorf("%w: model alias %q: model_name is required", errs.ErrInvalidArgument, alias.Alias)
		}
		if len(alias.ModelName) > MaxModelNameBytes {
			return fmt.Errorf("%w: model alias %q: model_name exceeds %d bytes", errs.ErrInvalidArgument, alias.Alias, MaxModelNameBytes)
		}
		if alias.Alias == alias.ModelName {
			return fmt.Errorf("%w: model alias %q conflicts with model name %q", errs.ErrInvalidArgument, alias.Alias, alias.ModelName)
		}

		if strings.TrimSpace(alias.Revision) == "" {
			return fmt.Errorf("%w: model alias %q: revision is required (immutable revision identity)", errs.ErrInvalidArgument, alias.Alias)
		}
		if len(alias.Revision) > MaxRevisionBytes {
			return fmt.Errorf("%w: model alias %q: revision exceeds %d bytes", errs.ErrInvalidArgument, alias.Alias, MaxRevisionBytes)
		}
		if !isValidRevisionSlug(alias.Revision) {
			return fmt.Errorf("%w: model alias %q: revision %q contains unsupported characters", errs.ErrInvalidArgument, alias.Alias, alias.Revision)
		}
		key := alias.ModelName + "@" + alias.Revision
		if _, dup := seenModelRevision[key]; dup {
			return fmt.Errorf("%w: duplicate model revision binding %q", errs.ErrInvalidArgument, key)
		}
		seenModelRevision[key] = struct{}{}
	}
	return nil
}

// validateToolPolicies memeriksa keunikan dan konsistensi kebijakan per-alat.
func (c RuntimeToolsConfig) validateToolPolicies() error {
	knownTools := map[string]bool{
		"runtime_status":            true,
		"list_approved_models":      true,
		"inspect_approved_model":    true,
		"list_available_backends":   true,
		"run_bounded_inference":     true,
		"get_runtime_health":        true,
		"get_runtime_metrics":       true,
		"get_inference_run_summary": true,
		"list_runtime_events":       true,
		"get_slo_summary":           true,
	}
	seen := make(map[string]struct{}, len(c.ToolPolicies))
	for i, p := range c.ToolPolicies {
		if strings.TrimSpace(p.Name) == "" {
			return fmt.Errorf("%w: tool policy %d: name is required", errs.ErrInvalidArgument, i)
		}
		if !knownTools[p.Name] {
			return fmt.Errorf("%w: tool policy %d: unknown tool %q", errs.ErrInvalidArgument, i, p.Name)
		}
		if _, dup := seen[p.Name]; dup {
			return fmt.Errorf("%w: duplicate tool policy for %q", errs.ErrInvalidArgument, p.Name)
		}
		seen[p.Name] = struct{}{}
		if p.Enabled && len(p.AuthorizedRoles) == 0 {
			return fmt.Errorf("%w: tool %q is enabled but has no authorized roles (default deny)", errs.ErrInvalidArgument, p.Name)
		}
		if p.MaxConcurrentCalls < 0 {
			return fmt.Errorf("%w: tool %q: max_concurrent_calls must not be negative", errs.ErrInvalidArgument, p.Name)
		}
		if p.MaxInputBytes < 0 {
			return fmt.Errorf("%w: tool %q: max_input_bytes must not be negative", errs.ErrInvalidArgument, p.Name)
		}
		if p.MaxOutputTokens < 0 {
			return fmt.Errorf("%w: tool %q: max_output_tokens must not be negative", errs.ErrInvalidArgument, p.Name)
		}
		if p.MaxContextTokens < 0 {
			return fmt.Errorf("%w: tool %q: max_context_tokens must not be negative", errs.ErrInvalidArgument, p.Name)
		}
	}
	return nil
}

// validateCallerIdentity memeriksa konfigurasi identitas pemanggil.
func (c RuntimeToolsConfig) validateCallerIdentity() error {
	if c.CallerIdentity.TrustedHeader != "" {
		h := strings.TrimSpace(c.CallerIdentity.TrustedHeader)
		if !isValidHeaderName(h) {
			return fmt.Errorf("%w: caller identity trusted_header %q is not a valid HTTP header name", errs.ErrInvalidArgument, h)
		}
		if strings.HasPrefix(strings.ToLower(h), "authorization") {
			return fmt.Errorf("%w: caller identity trusted_header %q must not be Authorization (bearer token is handled by TASK_45 transport)", errs.ErrInvalidArgument, h)
		}
	}
	if len(c.CallerIdentity.Principals) > MaxRuntimePrincipals {
		return fmt.Errorf("%w: caller identity principal limit %d exceeded", errs.ErrInvalidArgument, MaxRuntimePrincipals)
	}
	seenIDs := make(map[string]struct{}, len(c.CallerIdentity.Principals))
	for i, principal := range c.CallerIdentity.Principals {
		if strings.TrimSpace(principal.ID) == "" {
			return fmt.Errorf("%w: caller principal %d: id is required", errs.ErrInvalidArgument, i)
		}
		if len(principal.ID) > MaxAliasBytes || !isValidAliasSlug(principal.ID) {
			return fmt.Errorf("%w: caller principal %d: id %q must be a bounded lowercase slug", errs.ErrInvalidArgument, i, principal.ID)
		}
		if _, dup := seenIDs[principal.ID]; dup {
			return fmt.Errorf("%w: duplicate caller principal id %q", errs.ErrInvalidArgument, principal.ID)
		}
		seenIDs[principal.ID] = struct{}{}
		for _, role := range principal.Roles {
			if !isValidRoleName(role) {
				return fmt.Errorf("%w: caller principal %q: invalid role %q", errs.ErrInvalidArgument, principal.ID, role)
			}
		}
		if principal.TokenEnv != "" && !isValidEnvName(principal.TokenEnv) {
			return fmt.Errorf("%w: caller principal %q: token_env %q must be an uppercase environment variable name", errs.ErrInvalidArgument, principal.ID, principal.TokenEnv)
		}
	}
	return nil
}

// isValidRoleName memeriksa nama role: terbatas 64 byte, tanpa spasi atau
// karakter kontrol (role dibandingkan persis dengan konfigurasi policy alat).
func isValidRoleName(role string) bool {
	if role == "" || len(role) > 64 || strings.TrimSpace(role) != role {
		return false
	}
	for _, r := range role {
		if r <= ' ' || r == 0x7f {
			return false
		}
	}
	return true
}

// isValidEnvName memeriksa nama variabel lingkungan konvensional.
func isValidEnvName(name string) bool {
	if name == "" || len(name) > 64 {
		return false
	}
	for i, r := range name {
		if r >= 'A' && r <= 'Z' || r == '_' {
			continue
		}
		if i > 0 && r >= '0' && r <= '9' {
			continue
		}
		return false
	}
	return true
}

// validateQuotas memeriksa batas kuota.
func (c RuntimeToolsConfig) validateQuotas() error {
	if c.Quotas.MaxCallsPerCallerPerMinute < 0 {
		return fmt.Errorf("%w: max_calls_per_caller_per_minute must not be negative", errs.ErrInvalidArgument)
	}
	if c.Quotas.MaxConcurrentCallsPerCaller < 0 {
		return fmt.Errorf("%w: max_concurrent_calls_per_caller must not be negative", errs.ErrInvalidArgument)
	}
	if c.Quotas.MaxTotalConcurrentCalls < 0 {
		return fmt.Errorf("%w: max_total_concurrent_calls must not be negative", errs.ErrInvalidArgument)
	}
	return nil
}

// validateTimeouts memeriksa batas waktu.
func (c RuntimeToolsConfig) validateTimeouts() error {
	if c.Timeouts.MCPRequestTimeout <= 0 {
		return fmt.Errorf("%w: mcp_request_timeout must be positive", errs.ErrInvalidArgument)
	}
	if c.Timeouts.InferenceTimeout <= 0 {
		return fmt.Errorf("%w: inference_timeout must be positive", errs.ErrInvalidArgument)
	}
	// Inferensi tidak boleh melebihi batas permintaan MCP (fail closed).
	if c.Timeouts.InferenceTimeout > c.Timeouts.MCPRequestTimeout {
		return fmt.Errorf("%w: inference_timeout (%v) must not exceed mcp_request_timeout (%v)", errs.ErrInvalidArgument, c.Timeouts.InferenceTimeout, c.Timeouts.MCPRequestTimeout)
	}
	return nil
}

// validateConcurrency memeriksa batas bersamaan.
func (c RuntimeToolsConfig) validateConcurrency() error {
	if c.Concurrency.MaxInFlight < 1 {
		return fmt.Errorf("%w: max_in_flight must be positive", errs.ErrInvalidArgument)
	}
	if c.Concurrency.MaxQueueDepth < 0 {
		return fmt.Errorf("%w: max_queue_depth must not be negative", errs.ErrInvalidArgument)
	}
	return nil
}

// validateRetention memeriksa kebijakan retensi.
func (c RuntimeToolsConfig) validateRetention() error {
	if c.Retention.TTL <= 0 {
		return fmt.Errorf("%w: retention ttl must be positive", errs.ErrInvalidArgument)
	}
	if c.Retention.MaxRetainedResults < 0 {
		return fmt.Errorf("%w: max_retained_results must not be negative", errs.ErrInvalidArgument)
	}
	return nil
}

// isValidAliasSlug memeriksa alias hanya berisi karakter yang aman untuk
// digunakan sebagai kunci konfigurasi dan parameter alat.
func isValidAliasSlug(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if !((r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '-' || r == '_') {
			return false
		}
	}
	return true
}

// isValidRevisionSlug memeriksa revisi immutable hanya berisi karakter aman.
func isValidRevisionSlug(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if !((r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '-' || r == '_' || r == '.') {
			return false
		}
	}
	return true
}

// isValidHeaderName memeriksa nama header HTTP sesuai RFC 7230 (subset aman).
func isValidHeaderName(name string) bool {
	if name == "" {
		return false
	}
	for _, r := range name {
		if !((r >= 'A' && r <= 'Z') || (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') || r == '-' || r == '_') {
			return false
		}
	}
	return true
}
