package authz

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

// DefaultCacheMaxEntries adalah batas decision cache bawaan Engine.
const DefaultCacheMaxEntries = 4096

// decisionTTL membatasi umur satu keputusan cache. Kedaluwarsa entri
// tidak menggantikan invalidasi eksplisit saat policy atau hak akses
// berubah; keduanya dipakai bersama.
const decisionTTL = 5 * time.Minute

// EngineOptions mengonfigurasi Engine. Nilai nol pada field berarti
// default paket.
type EngineOptions struct {
	Now             func() time.Time
	CacheMaxEntries int
	// Recorder, bila diisi, menerima setiap keputusan Evaluate
	// (termasuk cache hit dan penolakan input) untuk audit.
	// Implementasi tidak boleh memanggil kembali Engine.
	Recorder DecisionRecorder
}

// DecisionRecorder menerima keputusan policy untuk pencatatan
// audit. Implementasi berada di paket audit (src/audit) atau
// adapter aplikasi; Engine tidak bergantung pada store audit
// mana pun secara langsung.
type DecisionRecorder interface {
	RecordDecision(principal identity.Principal, action Action, resource Resource, decision Decision)
}

// Engine mengevaluasi snapshot Policy secara deny-by-default dengan
// decision cache terbatas. Aman untuk pemakaian bersamaan.
//
// Urutan keputusan: input tidak valid atau principal kedaluwarsa
// ditolak tanpa membaca rule; rule deny yang cocok selalu menang;
// rule allow pertama yang cocok mengizinkan; selain itu ditolak.
type Engine struct {
	mu       sync.RWMutex
	policy   Policy
	now      func() time.Time
	maxCache int
	cache    map[string]cacheEntry
	order    []string
	recorder DecisionRecorder
}

type cacheEntry struct {
	decision        Decision
	principalTenant identity.TenantID
	resourceTenant  identity.TenantID
	expiresAt       time.Time
}

// NewEngine membuat Engine dari policy tervalidasi dengan opsi bawaan.
func NewEngine(policy Policy) (*Engine, error) {
	return NewEngineWithOptions(policy, EngineOptions{})
}

// NewEngineWithOptions membuat Engine dengan opsi eksplisit.
func NewEngineWithOptions(policy Policy, opts EngineOptions) (*Engine, error) {
	if err := policy.Validate(); err != nil {
		return nil, err
	}
	if opts.CacheMaxEntries < 0 {
		return nil, fmt.Errorf("%w: cache max entries must be non-negative", errs.ErrInvalidArgument)
	}
	now := opts.Now
	if now == nil {
		now = time.Now
	}
	maxCache := opts.CacheMaxEntries
	if maxCache == 0 {
		maxCache = DefaultCacheMaxEntries
	}
	return &Engine{
		policy:   policy.Clone(),
		now:      now,
		maxCache: maxCache,
		cache:    make(map[string]cacheEntry),
		recorder: opts.Recorder,
	}, nil
}

// PolicyVersion mengembalikan version snapshot policy aktif.
func (e *Engine) PolicyVersion() int64 {
	e.mu.RLock()
	defer e.mu.RUnlock()
	return e.policy.Version
}

// CacheLen mengembalikan jumlah entri decision cache saat ini.
func (e *Engine) CacheLen() int {
	e.mu.RLock()
	defer e.mu.RUnlock()
	return len(e.cache)
}

// Evaluate memutuskan apakah principal boleh melakukan action pada
// resource. Fungsi ini tidak pernah mengembalikan allow untuk input
// yang tidak valid; alasan penolakan ada di Decision.ReasonCode.
//
// Tidak ada parameter capability dari pemanggil atau output model:
// satu-satunya sumber hak adalah principal dari src/identity dan rule
// snapshot policy. Atribut resource tidak dapat mengangkat principal
// menjadi peran yang tidak dimilikinya.
//
// Bila Recorder dikonfigurasi, setiap keputusan (termasuk cache hit)
// dilaporkan kepadanya sesudah evaluasi selesai dan kunci engine
// dilepas.
func (e *Engine) Evaluate(p identity.Principal, a Action, r Resource) Decision {
	decision := e.evaluate(p, a, r)
	if e.recorder != nil {
		e.recorder.RecordDecision(p, a, r, decision)
	}
	return decision
}

func (e *Engine) evaluate(p identity.Principal, a Action, r Resource) Decision {
	now := e.now()
	version := e.PolicyVersion()
	deny := func(reason string, index int) Decision {
		return Decision{Allowed: false, ReasonCode: reason, PolicyVersion: version, RuleIndex: index}
	}
	if err := a.Validate(); err != nil {
		return deny(ReasonInvalidAction, -1)
	}
	if err := p.Validate(); err != nil || p.IsZero() {
		return deny(ReasonUnauthenticated, -1)
	}
	if p.Expired(now) {
		return deny(ReasonExpired, -1)
	}
	if err := r.Validate(); err != nil {
		return deny(ReasonInvalidResource, -1)
	}

	key := decisionKey(version, p, a, r)
	e.mu.RLock()
	entry, ok := e.cache[key]
	e.mu.RUnlock()
	if ok && now.Before(entry.expiresAt) {
		return entry.decision
	}

	e.mu.RLock()
	policy := e.policy
	e.mu.RUnlock()

	decision := Decision{Allowed: false, ReasonCode: ReasonNoAllowRule, PolicyVersion: policy.Version, RuleIndex: -1}
	allowIndex := -1
	for i := range policy.Rules {
		rule := policy.Rules[i]
		if !rule.matches(p, a, r) {
			continue
		}
		if rule.Effect == EffectDeny {
			decision.ReasonCode = ReasonExplicitDeny
			decision.RuleIndex = i
			e.storeCache(key, p.TenantID, r.Owner.TenantID, decision, now)
			return decision
		}
		if allowIndex < 0 {
			allowIndex = i
		}
	}
	if allowIndex >= 0 {
		decision.Allowed = true
		decision.ReasonCode = ReasonAllow
		decision.RuleIndex = allowIndex
	}
	e.storeCache(key, p.TenantID, r.Owner.TenantID, decision, now)
	return decision
}

// Authorize mengevaluasi dan mengembalikan error untuk penolakan:
// ErrUnauthenticated atau ErrUnauthorized yang mendukung errors.Is.
func (e *Engine) Authorize(p identity.Principal, a Action, r Resource) error {
	return e.Evaluate(p, a, r).Err()
}

// AuthorizeContext mengambil principal dari konteks lewat
// identity.RequirePrincipal lalu mengevaluasi. Boundary resource
// memanggil ini sebelum membaca data terproteksi atau
// mengalokasikan resource mahal.
func (e *Engine) AuthorizeContext(ctx context.Context, a Action, r Resource) error {
	p, err := identity.RequirePrincipal(ctx)
	if err != nil {
		return err
	}
	return e.Authorize(p, a, r)
}

// UpdatePolicy mengganti snapshot policy secara atomik dan
// mengosongkan seluruh decision cache. Policy tidak valid ditolak dan
// snapshot lama tetap aktif.
func (e *Engine) UpdatePolicy(policy Policy) error {
	if err := policy.Validate(); err != nil {
		return err
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	e.policy = policy.Clone()
	e.cache = make(map[string]cacheEntry)
	e.order = nil
	return nil
}

// InvalidateTenant menghapus keputusan cache yang melibatkan tenant
// pada principal atau pada resource owner. Dipanggil operator saat
// hak akses tenant dicabut atau diubah di luar UpdatePolicy.
func (e *Engine) InvalidateTenant(tenant identity.TenantID) {
	e.mu.Lock()
	defer e.mu.Unlock()
	for key, entry := range e.cache {
		if entry.principalTenant == tenant || entry.resourceTenant == tenant {
			delete(e.cache, key)
		}
	}
}

func (e *Engine) storeCache(key string, principalTenant, resourceTenant identity.TenantID, d Decision, now time.Time) {
	entry := cacheEntry{
		decision:        d,
		principalTenant: principalTenant,
		resourceTenant:  resourceTenant,
		expiresAt:       now.Add(decisionTTL),
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if d.PolicyVersion != e.policy.Version {
		return
	}
	if len(e.order) > 4*e.maxCache {
		e.order = e.order[:0]
		for existing := range e.cache {
			e.order = append(e.order, existing)
		}
	}
	if _, exists := e.cache[key]; !exists {
		e.order = append(e.order, key)
		for len(e.cache) >= e.maxCache && len(e.order) > 0 {
			oldest := e.order[0]
			e.order = e.order[1:]
			delete(e.cache, oldest)
		}
	}
	e.cache[key] = entry
}

// decisionKey mencanonicalkan seluruh input keputusan menjadi hash
// agar perubahan principal, resource, atau policy version tidak
// pernah memakai keputusan basi.
func decisionKey(version int64, p identity.Principal, a Action, r Resource) string {
	var b strings.Builder
	b.WriteString(fmt.Sprintf("v=%d", version))
	b.WriteString("\x00kind=" + string(p.Kind))
	b.WriteString("\x00pid=" + p.ID)
	b.WriteString("\x00tenant=" + string(p.TenantID))
	b.WriteString("\x00auth=" + string(p.AuthMethod))
	b.WriteString(fmt.Sprintf("\x00exp=%d", p.ExpiresAt.UnixNano()))
	b.WriteString("\x00roles=")
	for _, role := range sortedRoles(p.Roles) {
		writeKeyPart(&b, role)
	}
	b.WriteString("\x00pattrs=" + canonicalAttributes(p.Attributes))
	b.WriteString("\x00action=" + string(a))
	b.WriteString("\x00rkind=" + string(r.Kind))
	b.WriteString("\x00rid=" + r.ID)
	b.WriteString("\x00rtenant=" + string(r.Owner.TenantID))
	b.WriteString("\x00rowner=" + r.Owner.PrincipalID)
	b.WriteString("\x00rservice=" + r.Owner.ServiceID)
	b.WriteString("\x00rattrs=" + canonicalAttributes(r.Attributes))
	sum := sha256.Sum256([]byte(b.String()))
	return hex.EncodeToString(sum[:])
}

func sortedRoles(roles []identity.Role) []string {
	out := make([]string, len(roles))
	for i, role := range roles {
		out[i] = string(role)
	}
	sort.Strings(out)
	return out
}

// writeKeyPart menulis satu komponen key dengan prefix panjang
// ("<len>:<value>;") sehingga penggabungan daftar/peta yang nilai
// komponennya mengandung koma atau equals tidak pernah ambigu:
// ["admin","reader"] dan ["admin,reader"] menghasilkan urutan byte
// berbeda.
func writeKeyPart(b *strings.Builder, s string) {
	fmt.Fprintf(b, "%d:%s;", len(s), s)
}

func canonicalAttributes(attrs map[string]string) string {
	if len(attrs) == 0 {
		return ""
	}
	keys := make([]string, 0, len(attrs))
	for k := range attrs {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var b strings.Builder
	for _, k := range keys {
		writeKeyPart(&b, k)
		writeKeyPart(&b, attrs[k])
	}
	return b.String()
}
