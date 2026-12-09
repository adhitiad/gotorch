// Package gateway menyediakan HTTP inference API subset terversi untuk
// model lokal yang terdaftar di proses yang sama (topologi local-only
// TASK_17). Paket ini hanya memakai net/http standar Go: tidak ada
// dependensi jaringan khusus, dan paket model (inference/rag) tidak
// mengimpor paket ini.
//
// Kontrak subset (beku di audit T17.0):
//   - GET /healthz, /readyz, /diagnostics
//   - GET /v1/models, /v1/models/{id}
//   - POST /v1/chat/completions (termasuk SSE stream:true)
//   - POST /v1/embeddings
//
// Nama endpoint mengikuti bentuk OpenAI subset; itu tidak mengklaim
// kompatibilitas OpenAI penuh. Parameter sampling yang diakui tipe-nya
// divalidasi lalu diabaikan (sampling adalah konfigurasi konstruksi
// backend). Prompt, output model, dan dokumen tidak pernah ditulis ke
// log atau respons error oleh paket ini.
//
// Routing multi-worker, registrasi worker, dan auth penuh adalah
// subtask T17.2–T17.5 dan tidak diimplikasikan oleh paket ini.
package gateway

import (
	"context"
	"fmt"
	"net/http"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/observability"
)

// Usage adalah hitungan token yang dilaporkan backend untuk satu request.
// Nilai nol berarti backend tidak melaporkannya ( subset tetap melaporkan
// angka apa adanya). Server menormalkan TotalTokens bila backend tidak
// mengisinya.
type Usage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

func (u Usage) normalized() Usage {
	if u.PromptTokens < 0 {
		u.PromptTokens = 0
	}
	if u.CompletionTokens < 0 {
		u.CompletionTokens = 0
	}
	if u.TotalTokens <= 0 {
		u.TotalTokens = u.PromptTokens + u.CompletionTokens
	}
	return u
}

// ChatBackend adalah backend generation teks yang dipasok aplikasi.
// GenerateStream memanggil emit sinkron per delta dari goroutine
// pemanggil backend; emit yang gagal wajib menghentikan generation.
// Kedua metode wajib menghormati ctx (cancellation/disconnect klien).
type ChatBackend interface {
	Generate(ctx context.Context, prompt string, maxTokens int) (string, Usage, error)
	GenerateStream(ctx context.Context, prompt string, maxTokens int, emit func(delta string) error) (Usage, error)
}

// EmbedBackend adalah backend embedding yang dipasok aplikasi. Ia wajib
// mengembalikan tepat satu vektor per input dengan dimensi konsisten.
type EmbedBackend interface {
	Embed(ctx context.Context, inputs []string) ([][]float64, error)
}

// Model adalah satu model terdaftar. Minimal satu backend terisi; chat dan
// embeddings adalah kapabilitas yang berbeda dan tidak saling mengimplikasi.
type Model struct {
	ID           string
	Chat         ChatBackend
	Embed        EmbedBackend
	ContextLimit int    // 0 berarti backend menegakkan limitnya sendiri
	OwnedBy      string // kosong berarti "gotorch"
	// Quantization dan Platform mendeskripsikan backend lokal untuk
	// pencocokan routing (T17.3). Kosong berarti tidak dinyatakan:
	// kandidat lokal hanya cocok dengan request tanpa syarat itu.
	Quantization string
	Platform     string
}

func (m Model) validate() error {
	if !validModelID(m.ID) {
		return fmt.Errorf("%w: invalid model id %q", errs.ErrInvalidArgument, m.ID)
	}
	if m.Chat == nil && m.Embed == nil {
		return fmt.Errorf("%w: model %q has no backend", errs.ErrInvalidArgument, m.ID)
	}
	if m.ContextLimit < 0 {
		return fmt.Errorf("%w: model %q context limit must be non-negative", errs.ErrInvalidArgument, m.ID)
	}
	if m.Quantization != "" && !validToken(m.Quantization, 64) {
		return fmt.Errorf("%w: model %q invalid quantization %q", errs.ErrInvalidArgument, m.ID, m.Quantization)
	}
	if m.Platform != "" && !validPlatform(m.Platform) {
		return fmt.Errorf("%w: model %q invalid platform %q", errs.ErrInvalidArgument, m.ID, m.Platform)
	}
	return nil
}

func validModelID(id string) bool {
	if id == "" || len(id) > 128 {
		return false
	}
	for i := 0; i < len(id); i++ {
		c := id[i]
		ok := c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '.' || c == '_' || c == '-'
		if !ok {
			return false
		}
	}
	return true
}

func (m Model) ownedBy() string {
	if strings.TrimSpace(m.OwnedBy) == "" {
		return "gotorch"
	}
	return m.OwnedBy
}

// Config mengontrol batas server. Nilai nol berarti default konservatif
// (lihat withDefaults); nilai negatif ditolak.
type Config struct {
	// MaxBodyBytes membatasi body request JSON (http.MaxBytesReader).
	MaxBodyBytes int64
	// MaxPromptBytes membatasi prompt hasil assembly chat.
	MaxPromptBytes int
	// MaxMessages membatasi jumlah pesan dalam satu chat request.
	MaxMessages int
	// MaxTokensCap adalah cap keras untuk max_tokens yang diminta klien.
	MaxTokensCap int
	// DefaultMaxTokens dipakai bila klien tidak mengirim max_tokens.
	DefaultMaxTokens int
	// MaxEmbedInputs membatasi jumlah input satu embeddings request.
	MaxEmbedInputs int
	// MaxEmbedInputBytes membatasi byte per input embedding.
	MaxEmbedInputBytes int
	// MaxResponseBytes membatasi byte teks hasil generation (stream dan non-stream).
	MaxResponseBytes int64
	// MaxRequestDuration, bila > 0, membatasi durasi satu request (termasuk stream).
	MaxRequestDuration time.Duration
	// AuthToken, bila diisi, mewajibkan Authorization: Bearer <token> pada
	// semua endpoint kecuali /healthz. Auth penuh (scopes/kuota) adalah T17.5.
	AuthToken string
	// Router, bila diisi, mengalihkan eksekusi chat/embeddings lewat
	// routing+penjadwalan T17.3 alih-alih backend model langsung.
	Router *Router
	// ClientAuth, bila diisi, memverifikasi API key klien dan
	// menegakkan scopes per endpoint. Mengambil preseden atas AuthToken.
	ClientAuth ClientAuthenticator
	// TenantQuotas membatasi per tenant terautentikasi; DefaultTenantQuota
	// berlaku untuk tenant tanpa entri. Kuota hanya berlaku pada mode
	// terautentikasi (identitas ada).
	TenantQuotas       map[string]TenantQuota
	DefaultTenantQuota TenantQuota
	// TenantModels membatasi model yang boleh diakses tiap tenant:
	// tenant tanpa entri pada peta non-kosong ditolak semua model.
	TenantModels map[string][]string
	// AuditSink, bila diisi, menerima event audit terstruktur bebas payload.
	AuditSink AuditSink
	// Tracer, bila diisi, merekam span model.resolve di handler dan
	// diteruskan ke Router saat SetRouter dipanggil (sebelum Handler
	// disajikan). Nil berarti tanpa span yang direkam server.
	Tracer *observability.Tracer
	// SLODefinitions, bila diisi, dievaluasi pada setiap panggilan
	// /diagnostics terhadap snapshot health/memori server dan hasilnya
	// dilaporkan sebagai "slos". Metrik SLO yang sumbernya tidak
	// dimiliki server (registry aplikasi) berstatus insufficient_data.
	SLODefinitions []observability.SLODefinition
	// AlertRules dievaluasi terhadap SLODefinitions dengan evaluator
	// yang dipertahankan server; sinyal dilaporkan sebagai "alerts".
	AlertRules []observability.AlertRule
}

func (c Config) withDefaults() Config {
	if c.MaxBodyBytes == 0 {
		c.MaxBodyBytes = 1 << 20
	}
	if c.MaxPromptBytes == 0 {
		c.MaxPromptBytes = 64 << 10
	}
	if c.MaxMessages == 0 {
		c.MaxMessages = 64
	}
	if c.MaxTokensCap == 0 {
		c.MaxTokensCap = 1024
	}
	if c.DefaultMaxTokens == 0 {
		c.DefaultMaxTokens = 128
	}
	if c.MaxEmbedInputs == 0 {
		c.MaxEmbedInputs = 128
	}
	if c.MaxEmbedInputBytes == 0 {
		c.MaxEmbedInputBytes = 64 << 10
	}
	if c.MaxResponseBytes == 0 {
		c.MaxResponseBytes = 4 << 20
	}
	return c
}

// Validate memeriksa konfigurasi setelah default diterapkan.
func (c Config) Validate() error {
	c = c.withDefaults()
	if c.MaxBodyBytes < 0 || c.MaxPromptBytes < 0 || c.MaxMessages < 0 || c.MaxTokensCap < 0 ||
		c.DefaultMaxTokens < 0 || c.MaxEmbedInputs < 0 || c.MaxEmbedInputBytes < 0 || c.MaxResponseBytes < 0 {
		return fmt.Errorf("%w: gateway limits must be non-negative", errs.ErrInvalidArgument)
	}
	if c.DefaultMaxTokens > c.MaxTokensCap {
		return fmt.Errorf("%w: gateway default max tokens %d exceeds cap %d", errs.ErrInvalidArgument, c.DefaultMaxTokens, c.MaxTokensCap)
	}
	if c.MaxRequestDuration < 0 {
		return fmt.Errorf("%w: gateway max request duration must be non-negative", errs.ErrInvalidArgument)
	}
	if strings.ContainsAny(c.AuthToken, " \t\r\n") {
		return fmt.Errorf("%w: gateway auth token must not contain whitespace", errs.ErrInvalidArgument)
	}
	validateQuota := func(name string, q TenantQuota) error {
		if q.RatePerSecond < 0 || q.Burst < 0 || q.MaxConcurrent < 0 {
			return fmt.Errorf("%w: gateway tenant quota %s must be non-negative", errs.ErrInvalidArgument, name)
		}
		return nil
	}
	if err := validateQuota("default", c.DefaultTenantQuota); err != nil {
		return err
	}
	for tenant, q := range c.TenantQuotas {
		if err := validateQuota(tenant, q); err != nil {
			return err
		}
	}
	return validateSLOConfig(c.SLODefinitions, c.AlertRules)
}

// validateSLOConfig memeriksa definisi SLO dan aturan alert terhadap
// jenis SLO yang dirujuknya.
func validateSLOConfig(defs []observability.SLODefinition, rules []observability.AlertRule) error {
	byName := make(map[string]observability.SLOKind, len(defs))
	for _, def := range defs {
		if err := def.Validate(); err != nil {
			return err
		}
		if _, dup := byName[def.Name]; dup {
			return fmt.Errorf("%w: duplicate SLO definition %q", errs.ErrInvalidArgument, def.Name)
		}
		byName[def.Name] = def.Kind
	}
	seenRule := make(map[string]struct{}, len(rules))
	for _, rule := range rules {
		kind, ok := byName[rule.SLOName]
		if !ok {
			return fmt.Errorf("%w: alert rule %q references unknown SLO", errs.ErrInvalidArgument, rule.Name)
		}
		if err := rule.Validate(kind); err != nil {
			return err
		}
		if _, dup := seenRule[rule.Name]; dup {
			return fmt.Errorf("%w: duplicate alert rule %q", errs.ErrInvalidArgument, rule.Name)
		}
		seenRule[rule.Name] = struct{}{}
	}
	return nil
}

// Server adalah HTTP gateway local-only. Aman untuk pemakaian bersamaan;
// model terdaftar bersifat read-only setelah konstruksi.
type Server struct {
	models  map[string]Model
	order   []string
	cfg     Config
	router  atomic.Pointer[Router]
	now     func() time.Time
	limiter *tenantLimiter

	httpMu  sync.Mutex
	httpSrv *http.Server

	nextReqID    atomic.Uint64
	draining     atomic.Bool
	sloEvaluator *observability.AlertEvaluator
	fdMu         sync.Mutex
	fdCache      observability.FDInfo
	fdCachedAt   time.Time
	fdCacheSet   bool
	started      atomic.Int64
	completed    atomic.Int64
	failed       atomic.Int64
	active       atomic.Int64
}

// NewServer membuat server dari daftar model dan konfigurasi. Daftar
// kosong diizinkan (health tetap hidup, readyz 503, /v1/models kosong).
func NewServer(models []Model, cfg Config) (*Server, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	cfg = cfg.withDefaults()
	s := &Server{
		models: make(map[string]Model, len(models)),
		cfg:    cfg,
		now:    time.Now,
	}
	if len(cfg.AlertRules) > 0 {
		s.sloEvaluator = observability.NewAlertEvaluator(nil)
	}
	if len(cfg.TenantQuotas) > 0 || cfg.DefaultTenantQuota != (TenantQuota{}) {
		s.limiter = newTenantLimiter(cfg.TenantQuotas, cfg.DefaultTenantQuota, func() time.Time { return s.now() })
	}
	for _, m := range models {
		if err := m.validate(); err != nil {
			return nil, err
		}
		if _, dup := s.models[m.ID]; dup {
			return nil, fmt.Errorf("%w: duplicate model id %q", errs.ErrInvalidArgument, m.ID)
		}
		s.models[m.ID] = m
		s.order = append(s.order, m.ID)
	}
	sort.Strings(s.order)
	if cfg.Router != nil {
		s.SetRouter(cfg.Router)
	}
	return s, nil
}

// SetRouter memasang router untuk eksekusi chat/embeddings berikutnya.
// Backend lokal router diisi otomatis dari model statis server untuk
// model yang belum punya entri lokal di router. Panggil sebelum Handler
// disajikan; router yang diteruskan menjadi tanggung jawab Stop pemanggil
// (atau Server.Shutdown).
func (s *Server) SetRouter(r *Router) {
	if r == nil {
		s.router.Store(nil)
		return
	}
	for _, id := range s.order {
		m := s.models[id]
		r.addLocalIfAbsent(id, LocalBackend{
			Chat: m.Chat, Embed: m.Embed, ContextLimit: m.ContextLimit,
			Quantization: m.Quantization, Platform: m.Platform,
		})
	}
	if s.cfg.Tracer != nil {
		r.tracer = s.cfg.Tracer
	}
	s.router.Store(r)
}

// Handler mengembalikan http.Handler server (untuk embedding aplikasi,
// httptest, atau di balik listener aplikasi sendiri).
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", s.handleHealthz)
	mux.HandleFunc("/readyz", s.withIdentity(s.handleReadyz))
	mux.HandleFunc("/diagnostics", s.withIdentity(s.handleDiagnostics))
	mux.HandleFunc("/diagnostics/profile", s.withIdentity(s.handleProfile))
	mux.HandleFunc("/v1/models", s.withIdentity(s.handleModels))
	mux.HandleFunc("/v1/models/", s.withIdentity(s.handleModelByID))
	mux.HandleFunc("/v1/chat/completions", s.withIdentity(s.handleChat))
	mux.HandleFunc("/v1/embeddings", s.withIdentity(s.handleEmbeddings))
	return s.withRequestID(mux)
}

// ListenAndServe melayani sampai Shutdown dipanggil atau listener gagal.
// Server yang dibuat memakai timeout header/idle terbatas; TLS adalah
// tanggung jawab listener aplikasi (atau deployment loopback lokal).
func (s *Server) ListenAndServe(addr string) error {
	srv := &http.Server{
		Addr:              addr,
		Handler:           s.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       120 * time.Second,
	}
	s.httpMu.Lock()
	s.httpSrv = srv
	s.httpMu.Unlock()
	return srv.ListenAndServe()
}

// Shutdown melakukan graceful shutdown server HTTP yang berjalan (bila
// ada) lalu menghentikan router terpasang (bila ada) dengan context yang
// sama.
func (s *Server) Shutdown(ctx context.Context) error {
	s.draining.Store(true)
	s.httpMu.Lock()
	srv := s.httpSrv
	s.httpMu.Unlock()
	var err error
	if srv != nil {
		err = srv.Shutdown(ctx)
	}
	if router := s.router.Load(); router != nil {
		if stopErr := router.Stop(ctx); err == nil {
			err = stopErr
		}
	}
	return err
}

// Stats adalah counter request server untuk diagnostics.
type Stats struct {
	Started   int64 `json:"started"`
	Completed int64 `json:"completed"`
	Failed    int64 `json:"failed"`
	Active    int64 `json:"active"`
}

// Stats mengembalikan snapshot counter request saat ini.
func (s *Server) Stats() Stats {
	return Stats{
		Started:   s.started.Load(),
		Completed: s.completed.Load(),
		Failed:    s.failed.Load(),
		Active:    s.active.Load(),
	}
}
