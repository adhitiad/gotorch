package workflow

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/extension"
	"github.com/adhitiad/gotorch/src/observability"
)

// Error sentinel khusus tool workflow. Pemanggil dapat membedakan kegagalan
// registrasi/policy/rate-limit dari kegagalan handler dengan errors.Is.
var (
	ErrToolNotRegistered = errors.New("gotorch: workflow tool not registered")
	ErrToolNotAllowed    = errors.New("gotorch: workflow tool not allowed")
	ErrToolPolicyDenied  = errors.New("gotorch: workflow tool policy denied")
	ErrToolRateLimited   = errors.New("gotorch: workflow tool rate limited")
)

// ToolCapability adalah kapabilitas yang wajib dimiliki pemanggil agar tool
// boleh dipanggil (mis. "network:weather", "filesystem:read").
type ToolCapability string

func validCapabilityToken(s string) bool {
	if s == "" || len(s) > 64 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		isLetter := c >= 'a' && c <= 'z'
		isDigit := c >= '0' && c <= '9'
		if i == 0 {
			if !isLetter {
				return false
			}
			continue
		}
		if !isLetter && !isDigit && c != '_' && c != '-' && c != '.' && c != ':' {
			return false
		}
	}
	return true
}

// Validate memeriksa token capability/scope yang legal.
func (c ToolCapability) Validate() error {
	if !validCapabilityToken(string(c)) {
		return fmt.Errorf("%w: invalid tool capability %q", errs.ErrInvalidArgument, c)
	}
	return nil
}

// IdempotencyClass mengklasifikasikan keamanan pengulangan tool.
type IdempotencyClass string

const (
	// IdempotencyNone berarti operasi mungkin berside-effect dan tidak
	// boleh di-retry otomatis.
	IdempotencyNone IdempotencyClass = "none"
	// IdempotencyRetrySafe berarti operasi aman diulang tanpa kunci
	// (mis. pembacaan murni); retry otomatis diizinkan.
	IdempotencyRetrySafe IdempotencyClass = "retry_safe"
	// IdempotencyKeyed berarti caller wajib memberi kunci idempotency;
	// hasil sukses di-cache registry per kunci dan Invoke berikutnya
	// dengan kunci sama tidak menjalankan handler lagi.
	IdempotencyKeyed IdempotencyClass = "keyed"
)

func (c IdempotencyClass) Validate() error {
	switch c {
	case "", IdempotencyNone, IdempotencyRetrySafe, IdempotencyKeyed:
		return nil
	default:
		return fmt.Errorf("%w: unknown idempotency class %q", errs.ErrInvalidArgument, c)
	}
}

func (c IdempotencyClass) normalized() IdempotencyClass {
	if c == "" {
		return IdempotencyNone
	}
	return c
}

// RetryPolicy membatasi percobaan ulang handler. Hanya berlaku untuk tool
// yang klasifikasinya retry_safe atau keyed.
type RetryPolicy struct {
	// MaxAttempts adalah total percobaan termasuk percobaan pertama.
	// Nol berarti satu kali percobaan.
	MaxAttempts int
	Backoff     time.Duration
}

func (p *RetryPolicy) Validate() error {
	if p == nil {
		return nil
	}
	if p.MaxAttempts < 0 {
		return fmt.Errorf("%w: tool retry max attempts must be non-negative", errs.ErrInvalidArgument)
	}
	if p.Backoff < 0 {
		return fmt.Errorf("%w: tool retry backoff must be non-negative", errs.ErrInvalidArgument)
	}
	return nil
}

func (p *RetryPolicy) attempts() int {
	if p == nil || p.MaxAttempts <= 1 {
		return 1
	}
	return p.MaxAttempts
}

// RateLimit membatasi jumlah Invoke per tool dalam jendela waktu.
type RateLimit struct {
	MaxCalls int
	Window   time.Duration
}

func (r *RateLimit) Validate() error {
	if r == nil {
		return nil
	}
	if r.MaxCalls < 0 {
		return fmt.Errorf("%w: tool rate limit max calls must be non-negative", errs.ErrInvalidArgument)
	}
	if r.MaxCalls > 0 && r.Window <= 0 {
		return fmt.Errorf("%w: tool rate limit window must be positive when max calls is set", errs.ErrInvalidArgument)
	}
	if r.Window < 0 {
		return fmt.Errorf("%w: tool rate limit window must be non-negative", errs.ErrInvalidArgument)
	}
	return nil
}

// ToolCall adalah satu permintaan invokasi tool.
type ToolCall struct {
	Name    string
	Version string // kosong berarti versi tertinggi yang terdaftar
	Input   any
	// IdempotencyKey wajib untuk tool berklasifikasi keyed.
	IdempotencyKey string
	// TenantID dan Attempt diisi registry saat invokasi.
	TenantID string
	Attempt  int
}

// ToolFunc adalah handler tool yang diberikan aplikasi.
type ToolFunc func(ctx context.Context, call ToolCall) (any, error)

// Tool adalah kontrak satu tool terdaftar. Handler berjalan in-process
// dengan privilese yang sama seperti aplikasi pemanggil: registry adalah
// gerbang policy/allowlist, bukan sandbox.
type Tool struct {
	Name                 string
	Version              string // wajib major.minor.patch
	Description          string
	InputType            string
	OutputType           string
	RequiredCapabilities []ToolCapability
	RequiredSecretScopes []string
	TenantScoped         bool
	Timeout              time.Duration
	MaxConcurrent        int
	MaxResultBytes       int64
	Idempotency          IdempotencyClass
	Retry                *RetryPolicy
	RateLimit            *RateLimit
	ValidateInput        func(any) error
	ValidateOutput       func(any) error
	Handler              ToolFunc
}

// Validate memeriksa kontrak tool sebelum registrasi.
func (t Tool) Validate() error {
	if !nonEmptyTrimmed(t.Name) {
		return fmt.Errorf("%w: tool name is required", errs.ErrInvalidArgument)
	}
	if _, err := extension.ParseVersion(t.Version); err != nil {
		return fmt.Errorf("tool %q: %w", t.Name, err)
	}
	if !nonEmptyTrimmed(t.InputType) || !nonEmptyTrimmed(t.OutputType) {
		return fmt.Errorf("%w: tool %q input/output types are required", errs.ErrInvalidArgument, t.Name)
	}
	for _, cap := range t.RequiredCapabilities {
		if err := cap.Validate(); err != nil {
			return fmt.Errorf("tool %q: %w", t.Name, err)
		}
	}
	for _, scope := range t.RequiredSecretScopes {
		if !validCapabilityToken(scope) {
			return fmt.Errorf("%w: tool %q invalid secret scope %q", errs.ErrInvalidArgument, t.Name, scope)
		}
	}
	if t.Timeout < 0 {
		return fmt.Errorf("%w: tool %q timeout must be non-negative", errs.ErrInvalidArgument, t.Name)
	}
	if t.MaxConcurrent < 0 {
		return fmt.Errorf("%w: tool %q max concurrent must be non-negative", errs.ErrInvalidArgument, t.Name)
	}
	if t.MaxResultBytes < 0 {
		return fmt.Errorf("%w: tool %q max result bytes must be non-negative", errs.ErrInvalidArgument, t.Name)
	}
	if err := t.Idempotency.Validate(); err != nil {
		return fmt.Errorf("tool %q: %w", t.Name, err)
	}
	if err := t.Retry.Validate(); err != nil {
		return fmt.Errorf("tool %q: %w", t.Name, err)
	}
	if t.Retry != nil && t.Retry.MaxAttempts > 1 && t.Idempotency.normalized() == IdempotencyNone {
		return fmt.Errorf("%w: tool %q retry requires retry_safe or keyed idempotency", errs.ErrInvalidArgument, t.Name)
	}
	if err := t.RateLimit.Validate(); err != nil {
		return fmt.Errorf("tool %q: %w", t.Name, err)
	}
	if t.Handler == nil {
		return fmt.Errorf("%w: tool %q handler is required", errs.ErrInvalidArgument, t.Name)
	}
	return nil
}

func (t *Tool) clone() Tool {
	out := *t
	out.RequiredCapabilities = append([]ToolCapability(nil), t.RequiredCapabilities...)
	out.RequiredSecretScopes = append([]string(nil), t.RequiredSecretScopes...)
	if t.Retry != nil {
		r := *t.Retry
		out.Retry = &r
	}
	if t.RateLimit != nil {
		r := *t.RateLimit
		out.RateLimit = &r
	}
	return out
}

// ToolPolicy adalah policy per-run untuk invokasi tool. Default aman:
// tanpa allowlist, tidak ada tool yang boleh dipanggil.
type ToolPolicy struct {
	TenantID            string
	AllowedTools        []string
	AllowedCapabilities []ToolCapability
	SecretScopes        []string
}

func (p ToolPolicy) Validate() error {
	for _, name := range p.AllowedTools {
		if !nonEmptyTrimmed(name) {
			return fmt.Errorf("%w: tool policy allowed tool name is empty", errs.ErrInvalidArgument)
		}
	}
	for _, cap := range p.AllowedCapabilities {
		if err := cap.Validate(); err != nil {
			return err
		}
	}
	for _, scope := range p.SecretScopes {
		if !validCapabilityToken(scope) {
			return fmt.Errorf("%w: tool policy invalid secret scope %q", errs.ErrInvalidArgument, scope)
		}
	}
	return nil
}

func compareVersions(a, b extension.Version) int {
	if a.Major != b.Major {
		return a.Major - b.Major
	}
	if a.Minor != b.Minor {
		return a.Minor - b.Minor
	}
	return a.Patch - b.Patch
}

// ToolRegistry menyimpan tool terdaftar dan menegakkan policy, rate limit,
// konkurensi, timeout, retry, dan batas hasil pada setiap Invoke.
type ToolRegistry struct {
	// Tracer, bila diisi sebelum registry dipakai, merekam satu span
	// tool.execute per Invoke (termasuk penolakan policy/rate-limit).
	// Jangan ubah field ini setelah registry diterbitkan ke konkurensi.
	Tracer  *observability.Tracer
	mu      sync.Mutex
	tools   map[string][]*Tool // nama -> versi (terurut naik saat Register)
	sems    map[string]chan struct{}
	callLog map[string][]time.Time
	effects *EffectRegistry
	results map[string]any
	// resultsOrder adalah urutan FIFO kunci results untuk eviksi
	// berbatas (maxToolIdempotentResults); inflight menahan panggilan
	// keyed yang sedang berjalan agar duplikat konkuren menunggu dan
	// berbagi hasil alih-alih mengeksekusi handler dua kali.
	resultsOrder []string
	inflight     map[string]*toolInflightCall
}

// toolInflightCall adalah satu eksekusi keyed yang sedang berjalan;
// result/err ditetapkan sebelum done ditutup (happens-before untuk
// waiter yang membaca sesudah <-done).
type toolInflightCall struct {
	done   chan struct{}
	result any
	err    error
}

// maxToolIdempotentResults membatasi jumlah hasil idempotensi yang
// ditahan registry; entri tertua (FIFO) tereviktasi setelah batas ini.
const maxToolIdempotentResults = 1024

// NewToolRegistry membuat registry tool kosong.
func NewToolRegistry() *ToolRegistry {
	return &ToolRegistry{
		tools:   map[string][]*Tool{},
		sems:    map[string]chan struct{}{},
		callLog: map[string][]time.Time{},
		effects: NewEffectRegistry(),
		results: map[string]any{},
	}
}

func toolKey(name, canonicalVersion string) string { return name + "@" + canonicalVersion }

// Register memvalidasi dan mendaftarkan tool. Duplikat nama+versi ditolak.
func (r *ToolRegistry) Register(tool Tool) error {
	if err := tool.Validate(); err != nil {
		return err
	}
	version, _ := extension.ParseVersion(tool.Version)
	tool.Version = version.String()
	tool.Idempotency = tool.Idempotency.normalized()
	if r == nil {
		return errs.ErrInvalidArgument
	}
	clone := tool.clone()
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.tools == nil {
		r.tools = map[string][]*Tool{}
	}
	if r.sems == nil {
		r.sems = map[string]chan struct{}{}
	}
	if r.callLog == nil {
		r.callLog = map[string][]time.Time{}
	}
	if r.effects == nil {
		r.effects = NewEffectRegistry()
	}
	if r.results == nil {
		r.results = map[string]any{}
	}
	for _, existing := range r.tools[tool.Name] {
		if existing.Version == tool.Version {
			return fmt.Errorf("%w: tool %s already registered", errs.ErrInvalidArgument, toolKey(tool.Name, tool.Version))
		}
	}
	r.tools[tool.Name] = append(r.tools[tool.Name], &clone)
	sort.Slice(r.tools[tool.Name], func(i, j int) bool {
		vi, _ := extension.ParseVersion(r.tools[tool.Name][i].Version)
		vj, _ := extension.ParseVersion(r.tools[tool.Name][j].Version)
		return compareVersions(vi, vj) < 0
	})
	if clone.MaxConcurrent > 0 {
		r.sems[toolKey(clone.Name, clone.Version)] = make(chan struct{}, clone.MaxConcurrent)
	}
	return nil
}

// Lookup mengembalikan salinan tool. Version kosong memilih versi tertinggi.
func (r *ToolRegistry) Lookup(name, version string) (Tool, error) {
	if r == nil {
		return Tool{}, errs.ErrInvalidArgument
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	versions := r.tools[name]
	if len(versions) == 0 {
		return Tool{}, fmt.Errorf("%w: tool %q", ErrToolNotRegistered, name)
	}
	if version == "" {
		return versions[len(versions)-1].clone(), nil
	}
	parsed, err := extension.ParseVersion(version)
	if err != nil {
		return Tool{}, err
	}
	for _, tool := range versions {
		if tool.Version == parsed.String() {
			return tool.clone(), nil
		}
	}
	return Tool{}, fmt.Errorf("%w: tool %s", ErrToolNotRegistered, toolKey(name, parsed.String()))
}
