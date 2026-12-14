// Package main — runtime_policy.go mengatur definisi konfigurasi dan kebijakan
// untuk alat runtime MCP (TASK_46). Alat runtime DINONAKTIFKAN secara default.
// Operator harus secara eksplisit mengaktifkan fitur dan mengonfigurasi
// allowlist alias model yang immutable. Tidak ada rahasia atau jalur mesin
// mentah yang diekspos melalui status kebijakan.
//
// Implementasi alat runtime (inspeksi + inferensi terbatasi) ada di
// runtime_tools.go dan hanya tersedia bila konfigurasi lolos validasi (lihat
// runtime_policy_validate.go).
package main

import (
	"sort"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/observability"
)

// Bounds yang konsisten dengan src/registry (MaxNameBytes=64,
// MaxRevisionBytes=128, MaxTagBytes=64) agar alias allowlist tidak
// melampaui batas entri registry yang sudah ada. Didefinisikan lokal di
// sini agar runtime_policy tidak terikat langsung pada implementasi
// registry; registry hanya digunakan sebagai sumber entri model saat
// wiring T46.2/T46.3.
const (
	// MaxAliasBytes membatasi panjang alias model dalam allowlist.
	MaxAliasBytes = 64
	// MaxModelNameBytes membatasi panjang nama model yang direferensikan alias.
	MaxModelNameBytes = 64
	// MaxRevisionBytes membatasi panjang revisi immutable yang direferensikan alias.
	MaxRevisionBytes = 128
	// MaxModelAliases membatasi jumlah alias dalam allowlist satu server.
	MaxModelAliases = 256
	// MaxRuntimePrincipals membatasi jumlah principal pemanggil terkonfigurasi.
	MaxRuntimePrincipals = 256
	// DefaultMaxConcurrentCalls membatasi jumlah panggilan inferensi bersamaan
	// per model bila tidak dikonfigurasi.
	DefaultMaxConcurrentCalls = 4
	// DefaultMaxQueueDepth membatasi antrean inferensi per model.
	DefaultMaxQueueDepth = 8
	// DefaultRequestTimeout adalah batas waktu permintaan MCP untuk alat runtime.
	DefaultRequestTimeout = 30 * time.Second
	// DefaultInferenceTimeout adalah batas waktu inferensi tunggal per panggilan.
	DefaultInferenceTimeout = 30 * time.Second
	// DefaultMaxInputBytes membatasi ukuran input prompt/bytes per panggilan.
	DefaultMaxInputBytes = 64 << 10
	// DefaultMaxOutputTokens membatasi jumlah token output yang dihasilkan.
	DefaultMaxOutputTokens = 512
	// DefaultMaxContextTokens membatasi ukuran konteks model per panggilan.
	DefaultMaxContextTokens = 4096
	// DefaultRetentionTTL adalah durasi retensi hasil run bila asynchronous
	// diizinkan (T46.0 menunda asinkron; ini tersedia untuk tranche lanjutan).
	DefaultRetentionTTL = 10 * time.Minute
)

// RuntimeToolsConfig adalah konfigurasi keseluruhan untuk alat runtime MCP.
// Nilai nol berarti fitur DINONAKTIFKAN (default-off). Operator harus
// menyetel Enabled=true dan mengonfigurasi allowlist agar alat tersedia.
type RuntimeToolsConfig struct {
	// Enabled mengaktifkan alat runtime MCP. Default false.
	Enabled bool `json:"enabled"`

	// ModelAliases adalah allowlist alias model yang diizinkan operator.
	// Setiap alias memetakan ke nama model dan revisi immutable di registry.
	// Alias tidak boleh duplikat dan tidak boleh bertabrakan dengan nama model
	// lain dalam allowlist yang sama.
	ModelAliases []ModelAlias `json:"model_aliases,omitempty"`

	// ToolPolicies mendefinisikan kebijakan per-alat. Alat yang tidak terdaftar
	// dalam daftar ini dianggap disabled (default deny per alat).
	ToolPolicies []ToolPolicy `json:"tool_policies,omitempty"`

	// CallerIdentity mengatur bagaimana identitas pemanggil diturunkan.
	// Header caller tidak dipercaya; identitas berasal dari transport yang
	// terverifikasi (TASK_45 bearer auth) dan difederasi ke lapisan policy.
	CallerIdentity CallerIdentityConfig `json:"caller_identity,omitempty"`

	// Quotas adalah batas per-pemanggil dan global.
	Quotas QuotaConfig `json:"quotas,omitempty"`

	// Timeouts adalah batas waktu untuk permintaan MCP dan inferensi.
	Timeouts TimeoutConfig `json:"timeouts,omitempty"`

	// Concurrency adalah batas pemrosesan bersamaan.
	Concurrency ConcurrencyConfig `json:"concurrency,omitempty"`

	// Retention adalah kebijakan retensi hasil/run.
	Retention RetentionConfig `json:"retention,omitempty"`

	// SLODefinitions adalah SLO terdeklarasi deployment yang dievaluasi
	// get_slo_summary (TASK_47 T47.3). Kosong berarti tidak ada SLO
	// yang dinyatakan operator; ReferenceSLOs TASK_21 tidak pernah
	// diekspos otomatis sebagai SLO deployment.
	SLODefinitions []observability.SLODefinition `json:"slo_definitions,omitempty"`
}

// MaxSLODefinitions membatasi jumlah definisi SLO terkonfigurasi satu
// server (TASK_47 T47.3).
const MaxSLODefinitions = 16

// ModelAlias adalah satu entri allowlist: alias operator yang opaque memetakan
// ke nama model dan revisi immutable. Revisi tidak boleh berubah selama alias
// aktif (binding immutable, TASK_19 T19.5).
type ModelAlias struct {
	// Alias adalah nama pendek yang dipakai klien MCP untuk merujuk model.
	// Harus unik dalam allowlist dan tidak boleh sama dengan ModelName.
	Alias string `json:"alias"`

	// ModelName adalah nama model di registry yang direferensikan alias ini.
	ModelName string `json:"model_name"`

	// Revision adalah identitas revisi immutable yang terkunci pada alias.
	// Harus diisi; kosong berarti alias tidak dapat diverifikasi.
	Revision string `json:"revision"`
}

// ToolPolicy mendefinisikan kebijakan untuk satu alat runtime.
type ToolPolicy struct {
	// Name adalah nama alat (mis. "runtime_status", "run_bounded_inference").
	Name string `json:"name"`

	// Enabled mengaktifkan alat ini. Default false (default deny per alat).
	Enabled bool `json:"enabled"`

	// AuthorizedRoles adalah daftar role pemanggil yang diizinkan memanggil alat.
	// Kosong berarti tidak ada role yang diizinkan (alat tetap disabled meski
	// Enabled=true).
	AuthorizedRoles []string `json:"authorized_roles,omitempty"`

	// MaxConcurrentCalls membatasi jumlah pemanggilan bersamaan untuk alat ini.
	MaxConcurrentCalls int `json:"max_concurrent_calls,omitempty"`

	// MaxInputBytes membatasi ukuran input yang diterima alat ini.
	MaxInputBytes int64 `json:"max_input_bytes,omitempty"`

	// MaxOutputTokens membatasi jumlah token output (hanya run_bounded_inference).
	MaxOutputTokens int `json:"max_output_tokens,omitempty"`

	// MaxContextTokens membatasi ukuran konteks model (hanya run_bounded_inference).
	MaxContextTokens int `json:"max_context_tokens,omitempty"`
}

// CallerIdentityConfig mengatur pengurunan identitas pemanggil.
type CallerIdentityConfig struct {
	// RequireAuthenticated dicatat untuk kompatibilitas konfigurasi. Alat
	// runtime selalu mensyaratkan pemanggil terautentikasi (fail closed)
	// terlepas dari nilai ini; false tidak pernah membuka akses.
	RequireAuthenticated bool `json:"require_authenticated"`

	// TrustedHeader adalah header transport yang dapat membawa identitas
	// pemanggil yang sudah diverifikasi oleh reverse proxy. Kosong berarti
	// tidak ada header yang dipercaya (identitas hanya dari bearer TASK_45).
	TrustedHeader string `json:"trusted_header,omitempty"`

	// Principals adalah identitas pemanggil terkonfigurasi operator beserta
	// role-nya. Token tidak pernah disimpan di konfigurasi: TokenEnv hanya
	// menamai variabel lingkungan yang dibaca sekali saat startup (snapshot;
	// rotasi token membutuhkan restart terkontrol proses).
	Principals []CallerPrincipal `json:"principals,omitempty"`
}

// CallerPrincipal adalah satu identitas pemanggil terverifikasi beserta
// role otorisasinya untuk lapisan policy alat runtime.
type CallerPrincipal struct {
	// ID adalah identifier principal yang stabil (slug lowercase).
	ID string `json:"id"`

	// Roles adalah role yang diberikan kepada principal ini.
	Roles []string `json:"roles,omitempty"`

	// TokenEnv adalah nama variabel lingkungan berisi bearer token
	// principal. Kosong berarti principal hanya dapat diidentifikasi lewat
	// TrustedHeader terkonfigurasi atau caller ID stdio eksplisit operator.
	TokenEnv string `json:"token_env,omitempty"`
}

// QuotaConfig adalah batas kuota.
type QuotaConfig struct {
	// MaxCallsPerCallerPerMinute adalah batas panggilan per pemanggil per menit.
	MaxCallsPerCallerPerMinute int `json:"max_calls_per_caller_per_minute,omitempty"`

	// MaxConcurrentCallsPerCaller adalah batas panggilan bersamaan per pemanggil.
	MaxConcurrentCallsPerCaller int `json:"max_concurrent_calls_per_caller,omitempty"`

	// MaxTotalConcurrentCalls adalah batas panggilan bersamaan di seluruh server.
	MaxTotalConcurrentCalls int `json:"max_total_concurrent_calls,omitempty"`
}

// TimeoutConfig adalah batas waktu.
type TimeoutConfig struct {
	// MCPRequestTimeout adalah batas waktu keseluruhan permintaan MCP untuk alat runtime.
	MCPRequestTimeout time.Duration `json:"mcp_request_timeout,omitempty"`

	// InferenceTimeout adalah batas waktu inferensi tunggal per panggilan.
	InferenceTimeout time.Duration `json:"inference_timeout,omitempty"`
}

// ConcurrencyConfig adalah batas pemrosesan bersamaan.
type ConcurrencyConfig struct {
	// MaxInFlight adalah jumlah inferensi yang boleh berjalan bersamaan per model.
	MaxInFlight int `json:"max_in_flight,omitempty"`

	// MaxQueueDepth adalah jumlah antrean inferensi per model.
	MaxQueueDepth int `json:"max_queue_depth,omitempty"`
}

// RetentionConfig adalah kebijakan retensi hasil/run.
type RetentionConfig struct {
	// TTL adalah durasi hasil run disimpan bila asynchronous diizinkan.
	TTL time.Duration `json:"ttl,omitempty"`

	// MaxRetainedResults adalah jumlah hasil run yang paling banyak dipertahankan.
	MaxRetainedResults int `json:"max_retained_results,omitempty"`
}

// RuntimePolicy mengelola konfigurasi kebijakan runtime dan menyediakan
// status aman yang dapat diekspos kepada klien MCP tanpa rahasia atau jalur
// mesin mentah.
type RuntimePolicy struct {
	mu      sync.RWMutex
	config  RuntimeToolsConfig
	enabled bool
	// toolByName memetakan nama alat ke kebijakanya untuk pencarian cepat.
	toolByName map[string]ToolPolicy
	// aliasByName memetakan alias ke entri allowlist.
	aliasByName map[string]ModelAlias
}

// NewRuntimePolicy membuat kebijakan dari konfigurasi. Error bila konfigurasi
// tidak aman atau tidak lengkap saat fitur enabled.
func NewRuntimePolicy(config RuntimeToolsConfig) (*RuntimePolicy, error) {
	cp := config.withDefaults()
	if err := cp.Validate(); err != nil {
		return nil, err
	}
	policy := &RuntimePolicy{
		config:      cp,
		enabled:     cp.Enabled,
		toolByName:  make(map[string]ToolPolicy, len(cp.ToolPolicies)),
		aliasByName: make(map[string]ModelAlias, len(cp.ModelAliases)),
	}
	for _, p := range cp.ToolPolicies {
		policy.toolByName[p.Name] = p
	}
	for _, a := range cp.ModelAliases {
		policy.aliasByName[a.Alias] = a
	}
	return policy, nil
}

// Enabled melaporkan apakah fitur runtime tools diaktifkan.
func (p *RuntimePolicy) Enabled() bool {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return p.enabled
}

// Config mengembalikan salinan konfigurasi (tanpa rahasia; konfigurasi ini
// tidak menyimpan token atau jalur mentah).
func (p *RuntimePolicy) Config() RuntimeToolsConfig {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return p.config
}

// SafeStatus mengembalikan status kebijakan yang aman untuk diekspos kepada
// klien MCP. Tidak ada token, jalur berkas mentah, atau detail internal
// server yang dikembalikan.
func (p *RuntimePolicy) SafeStatus() map[string]any {
	p.mu.RLock()
	defer p.mu.RUnlock()
	aliases := make([]map[string]any, 0, len(p.aliasByName))
	for _, a := range p.aliasByName {
		aliases = append(aliases, map[string]any{
			"alias":      a.Alias,
			"model_name": a.ModelName,
			"revision":   a.Revision,
		})
	}
	sort.Slice(aliases, func(i, j int) bool { return aliases[i]["alias"].(string) < aliases[j]["alias"].(string) })
	tools := make([]map[string]any, 0, len(p.toolByName))
	for _, t := range p.toolByName {
		tools = append(tools, map[string]any{
			"name":       t.Name,
			"enabled":    t.Enabled,
			"authorized": len(t.AuthorizedRoles) > 0,
		})
	}
	sort.Slice(tools, func(i, j int) bool { return tools[i]["name"].(string) < tools[j]["name"].(string) })
	return map[string]any{
		"enabled":       p.enabled,
		"default_deny":  true,
		"model_aliases": aliases,
		"tools":         tools,
		"timeouts": map[string]any{
			"mcp_request_timeout": p.config.Timeouts.MCPRequestTimeout.String(),
			"inference_timeout":   p.config.Timeouts.InferenceTimeout.String(),
		},
		"concurrency": map[string]any{
			"max_in_flight":   p.config.Concurrency.MaxInFlight,
			"max_queue_depth": p.config.Concurrency.MaxQueueDepth,
		},
		"retention": map[string]any{
			"ttl":         p.config.Retention.TTL.String(),
			"max_results": p.config.Retention.MaxRetainedResults,
		},
	}
}

// ToolAllowed melaporkan apakah alat dengan nama tersebut diizinkan untuk
// pemanggil dengan role yang diberikan. Default deny: alat yang tidak
// terdaftar atau tidak enabled ditolak.
func (p *RuntimePolicy) ToolAllowed(tool string, callerRoles []string) bool {
	p.mu.RLock()
	defer p.mu.RUnlock()
	policy, ok := p.toolByName[tool]
	if !ok || !policy.Enabled {
		return false
	}
	if len(policy.AuthorizedRoles) == 0 {
		return false
	}
	for _, r := range callerRoles {
		for _, allowed := range policy.AuthorizedRoles {
			if r == allowed {
				return true
			}
		}
	}
	return false
}

// ModelAliasFor mengembalikan entri allowlist untuk alias, atau false bila
// alias tidak ada atau fitur disabled. Tidak bocorkan apakah alias terlindungi
// ada bila fitur disabled atau alias tidak ditemukan.
func (p *RuntimePolicy) ModelAliasFor(alias string) (ModelAlias, bool) {
	p.mu.RLock()
	defer p.mu.RUnlock()
	if !p.enabled {
		return ModelAlias{}, false
	}
	a, ok := p.aliasByName[alias]
	if !ok {
		return ModelAlias{}, false
	}
	return a, true
}

// Aliases mengembalikan daftar semua alias yang diizinkan (hanya bila enabled).
func (p *RuntimePolicy) Aliases() []string {
	p.mu.RLock()
	defer p.mu.RUnlock()
	if !p.enabled {
		return nil
	}
	names := make([]string, 0, len(p.aliasByName))
	for name := range p.aliasByName {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

// CancelPropagation menjelaskan interaksi antara pembatalan permintaan MCP dan
// konteks inferensi. Konteks permintaan MCP diturunkan ke konteks inferensi
// melalui context.WithTimeout dengan inference_timeout. Pembatalan permintaan
// MCP (klien putus atau deadline terlampaui) menyebarkan ke inferensi sehingga
// backend berhenti bekerja secepat aman. Tidak ada run registry asinkron pada
// tranche ini; inferensi sinkron dan memblokir hingga selesai atau dibatalkan.
const CancelPropagation = "mcp_request_ctx -> context.WithTimeout(inference_timeout) -> backend.Infer(ctx); MCP cancellation propagates to inference; synchronous run only, no result registry"
