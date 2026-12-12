package quota

import (
	"context"
	"fmt"
	"math"
	"sort"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

const (
	defaultReservationTTL       = 5 * time.Minute
	defaultIdempotencyRetention = 5 * time.Minute
	maxIdempotencyKeyBytes      = 256
)

// Config mengonfigurasi Manager. Budgets adalah budget eksplisit per
// tenant; tenant tanpa entri memakai Default. Default kosong berarti
// tanpa batas dan hanya boleh dipilih operator secara sadar.
type Config struct {
	Budgets              map[identity.TenantID]Budget
	Default              Budget
	Now                  func() time.Time
	ReservationTTL       time.Duration
	IdempotencyRetention time.Duration
	Engine               *authz.Engine
	// Recorder, bila diisi, menerima setiap penolakan kuota untuk
	// audit (T22.6). Implementasi tidak boleh memanggil kembali
	// Manager; panggilan dilakukan saat kunci Manager terpegang
	// sehingga implementasi harus cepat dan non-blocking.
	Recorder ExceededRecorder
}

// ExceededRecorder menerima penolakan kuota untuk pencatatan
// audit. Implementasi berada di paket audit (src/audit) atau
// adapter aplikasi.
type ExceededRecorder interface {
	RecordQuotaExceeded(ctx context.Context, tenant identity.TenantID, dim Dimension, limit int64, retryAfter time.Duration, permanent bool)
}

// ReserveOptions mengontrol satu reservasi.
type ReserveOptions struct {
	// IdempotencyKey membuat retry dengan kunci sama (per tenant)
	// mengembalikan reservasi yang sama tanpa membebankan ulang.
	IdempotencyKey string
	// TTL adalah lease reservasi; nol berarti TTL bawaan Manager.
	TTL time.Duration
	// BypassLimits melewati pemeriksaan batas (biaya tetap tercatat).
	// Wajib lolos authz.ActionQuotaOverride bila Engine dikonfigurasi;
	// tanpa Engine, bypass selalu ditolak (fail-closed). Penghitungan
	// gauge/window tetap memeriksa overflow aritmetika.
	BypassLimits bool
}

type Manager struct {
	mu             sync.Mutex
	now            func() time.Time
	budgets        map[identity.TenantID]Budget
	defaultBudget  Budget
	reservationTTL time.Duration
	idemRetention  time.Duration
	engine         *authz.Engine
	recorder       ExceededRecorder
	tenants        map[identity.TenantID]*tenantState
	active         map[*reservationCore]struct{}
	idem           map[string]*reservationCore
}

// NewManager membuat Manager dari konfigurasi tervalidasi.
func NewManager(cfg Config) (*Manager, error) {
	if err := cfg.Default.Validate(); err != nil {
		return nil, err
	}
	for _, budget := range cfg.Budgets {
		if err := budget.Validate(); err != nil {
			return nil, err
		}
	}
	if cfg.ReservationTTL < 0 || cfg.IdempotencyRetention < 0 {
		return nil, fmt.Errorf("%w: quota TTL values must not be negative", errs.ErrInvalidArgument)
	}
	now := cfg.Now
	if now == nil {
		now = time.Now
	}
	ttl := cfg.ReservationTTL
	if ttl == 0 {
		ttl = defaultReservationTTL
	}
	retention := cfg.IdempotencyRetention
	if retention == 0 {
		retention = defaultIdempotencyRetention
	}
	m := &Manager{
		now:            now,
		budgets:        make(map[identity.TenantID]Budget, len(cfg.Budgets)),
		defaultBudget:  cfg.Default.Clone(),
		reservationTTL: ttl,
		idemRetention:  retention,
		engine:         cfg.Engine,
		recorder:       cfg.Recorder,
		tenants:        make(map[identity.TenantID]*tenantState),
		active:         make(map[*reservationCore]struct{}),
		idem:           make(map[string]*reservationCore),
	}
	for tenant, budget := range cfg.Budgets {
		m.budgets[tenant] = budget.Clone()
	}
	return m, nil
}

func (m *Manager) budgetFor(tenant identity.TenantID) Budget {
	if budget, ok := m.budgets[tenant]; ok {
		return budget
	}
	return m.defaultBudget
}

// UpdateBudget mengganti budget satu tenant. Reservasi aktif tetap
// terbebankan; pemeriksaan berikutnya memakai batas baru.
func (m *Manager) UpdateBudget(tenant identity.TenantID, budget Budget) error {
	if err := tenant.Validate(); err != nil {
		return err
	}
	if err := budget.Validate(); err != nil {
		return err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.budgets[tenant] = budget.Clone()
	return nil
}

// UpdateDefaultBudget mengganti budget default untuk tenant tanpa
// entri eksplisit.
func (m *Manager) UpdateDefaultBudget(budget Budget) error {
	if err := budget.Validate(); err != nil {
		return err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.defaultBudget = budget.Clone()
	return nil
}

// Reserve membebankan costs ke anggaran tenant milik principal
// kontekstual. Bila satu dimensi saja melampaui batas, tidak ada
// dimensi yang dibebankan dan error mengembalikan *ExceededError.
func (m *Manager) Reserve(ctx context.Context, costs map[Dimension]int64, opts ReserveOptions) (*Reservation, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("quota reserve: %w", err)
	}
	p, err := identity.RequirePrincipal(ctx)
	if err != nil {
		return nil, err
	}
	tenant := p.TenantID
	if tenant.IsZero() {
		return nil, fmt.Errorf("%w: principal has no tenant for quota reservation", errs.ErrUnauthenticated)
	}
	ordered, err := validateCosts(costs)
	if err != nil {
		return nil, err
	}
	if opts.TTL < 0 {
		return nil, fmt.Errorf("%w: reservation TTL must not be negative", errs.ErrInvalidArgument)
	}
	if opts.IdempotencyKey != "" {
		if err := identity.ValidateID(opts.IdempotencyKey, "idempotency key", maxIdempotencyKeyBytes); err != nil {
			return nil, err
		}
	}
	if opts.BypassLimits {
		if err := m.authorizeOverride(ctx, tenant); err != nil {
			return nil, err
		}
	}

	ttl := opts.TTL
	if ttl == 0 {
		ttl = m.reservationTTL
	}
	now := m.now()
	idemKey := ""
	if opts.IdempotencyKey != "" {
		idemKey = string(tenant) + "\x00" + opts.IdempotencyKey
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	m.sweepLocked(now)

	if idemKey != "" {
		if existing, ok := m.idem[idemKey]; ok {
			if !sameCosts(existing.costs, costs) {
				return nil, fmt.Errorf("%w: idempotency key reused with different costs", errs.ErrInvalidArgument)
			}
			// Jangan mengembalikan reservasi hasil bypass kepada retry
			// yang tidak lagi meminta bypass: handle itu melewati batas
			// yang tidak diotorisasi oleh pemanggil kedua.
			if existing.bypass != opts.BypassLimits {
				return nil, fmt.Errorf("%w: idempotency key reused with different bypass options", errs.ErrInvalidArgument)
			}
			if existing.state == reservationActive {
				return &Reservation{mgr: m, core: existing}, nil
			}
			// Record idempotency dari reservasi yang sudah lepas/kedaluwarsa
			// tidak boleh menghidupkan handle Done sebagai reservasi gratis:
			// retry dalam retensi harus membebankan ulang sebagai reservasi
			// baru, bukan menjalankan fn tanpa charge.
			delete(m.idem, idemKey)
		}
	}

	state, known := m.tenants[tenant]
	if !known {
		// State sementara untuk pemeriksaan; hanya disimpan bila reservasi
		// berhasil diterapkan, agar tenant yang pemeriksaannya selalu
		// ditolak tidak menumbuhkan peta tenants tanpa batas.
		state = newTenantState()
	}
	budget := m.budgetFor(tenant)
	for _, dim := range ordered {
		if exceeded := m.checkLocked(state, budget, tenant, dim, costs[dim], now, opts.BypassLimits); exceeded != nil {
			if m.recorder != nil {
				m.recorder.RecordQuotaExceeded(ctx, tenant, exceeded.Dimension, exceeded.Limit, exceeded.RetryAfter, exceeded.Permanent)
			}
			return nil, exceeded
		}
	}
	m.tenants[tenant] = state
	m.applyLocked(state, budget, ordered, costs, now, opts.BypassLimits)

	core := &reservationCore{
		tenant:    tenant,
		costs:     cloneCosts(costs),
		expiresAt: now.Add(ttl),
		state:     reservationActive,
		idemKey:   idemKey,
		bypass:    opts.BypassLimits,
	}
	m.active[core] = struct{}{}
	if idemKey != "" {
		m.idem[idemKey] = core
	}
	return &Reservation{mgr: m, core: core}, nil
}

func (m *Manager) checkLocked(state *tenantState, budget Budget, tenant identity.TenantID, dim Dimension, cost int64, now time.Time, bypass bool) *ExceededError {
	if cost > math.MaxInt64-state.gauge[dim] {
		return &ExceededError{Tenant: tenant, Dimension: dim, Limit: math.MaxInt64, Permanent: true}
	}
	limit, ok := budget.Limit(dim)
	if !ok || limit.IsUnlimited() {
		return nil
	}
	if limit.WindowLimit > 0 {
		current := state.windows[windowKeyFor(dim, limit.Window, now)]
		// Counter window juga harus bebas overflow saat bypass aktif.
		if cost > math.MaxInt64-current {
			return &ExceededError{Tenant: tenant, Dimension: dim, Limit: math.MaxInt64, Permanent: true}
		}
		if !bypass {
			if cost > limit.WindowLimit {
				return &ExceededError{Tenant: tenant, Dimension: dim, Limit: limit.WindowLimit, Permanent: true}
			}
			if current > limit.WindowLimit || cost > limit.WindowLimit-current {
				return &ExceededError{
					Tenant: tenant, Dimension: dim, Limit: limit.WindowLimit,
					RetryAfter: timeUntilNextWindow(limit.Window, now),
				}
			}
		}
	}
	if bypass {
		return nil
	}
	if limit.MaxInFlight > 0 {
		if cost > limit.MaxInFlight {
			return &ExceededError{Tenant: tenant, Dimension: dim, Limit: limit.MaxInFlight, Permanent: true}
		}
		current := state.gauge[dim]
		if current > limit.MaxInFlight || cost > limit.MaxInFlight-current {
			return &ExceededError{Tenant: tenant, Dimension: dim, Limit: limit.MaxInFlight}
		}
	}
	if limit.Burst > 0 || limit.RatePerSecond > 0 {
		capacity := limit.burstCapacity()
		if cost > capacity {
			return &ExceededError{Tenant: tenant, Dimension: dim, Limit: capacity, Permanent: true}
		}
		bucket := m.bucketForLocked(state, dim, limit, now)
		if bucket.tokens < float64(cost) {
			exceeded := &ExceededError{Tenant: tenant, Dimension: dim, Limit: capacity}
			if limit.RatePerSecond > 0 {
				deficit := float64(cost) - bucket.tokens
				exceeded.RetryAfter = time.Duration(deficit / limit.RatePerSecond * float64(time.Second))
			} else {
				exceeded.Permanent = true
			}
			return exceeded
		}
	}
	return nil
}

func (m *Manager) bucketForLocked(state *tenantState, dim Dimension, limit DimensionLimit, now time.Time) *bucketState {
	bucket := state.buckets[dim]
	if bucket == nil {
		bucket = &bucketState{tokens: float64(limit.burstCapacity()), last: now}
		state.buckets[dim] = bucket
		return bucket
	}
	if limit.RatePerSecond > 0 && now.After(bucket.last) {
		bucket.tokens += now.Sub(bucket.last).Seconds() * limit.RatePerSecond
		if capacity := float64(limit.burstCapacity()); bucket.tokens > capacity {
			bucket.tokens = capacity
		}
		bucket.last = now
	}
	return bucket
}

func (m *Manager) applyLocked(state *tenantState, budget Budget, dims []Dimension, costs map[Dimension]int64, now time.Time, bypass bool) {
	for _, dim := range dims {
		cost := costs[dim]
		state.gauge[dim] += cost
		limit, ok := budget.Limit(dim)
		if !ok {
			continue
		}
		if limit.WindowLimit > 0 {
			state.windows[windowKeyFor(dim, limit.Window, now)] += cost
		}
		if !bypass && (limit.Burst > 0 || limit.RatePerSecond > 0) {
			bucket := m.bucketForLocked(state, dim, limit, now)
			bucket.tokens -= float64(cost)
		}
	}
}

func validateCosts(costs map[Dimension]int64) ([]Dimension, error) {
	if len(costs) == 0 {
		return nil, fmt.Errorf("%w: quota reservation needs at least one dimension cost", errs.ErrInvalidArgument)
	}
	if len(costs) > len(AllDimensions()) {
		return nil, fmt.Errorf("%w: quota reservation has too many dimensions", errs.ErrInvalidArgument)
	}
	ordered := make([]Dimension, 0, len(costs))
	for dim, cost := range costs {
		if err := dim.Validate(); err != nil {
			return nil, err
		}
		if cost <= 0 {
			return nil, fmt.Errorf("%w: quota dimension cost must be positive", errs.ErrInvalidArgument)
		}
		ordered = append(ordered, dim)
	}
	sort.Slice(ordered, func(i, j int) bool { return ordered[i] < ordered[j] })
	return ordered, nil
}

func cloneCosts(costs map[Dimension]int64) map[Dimension]int64 {
	out := make(map[Dimension]int64, len(costs))
	for dim, cost := range costs {
		out[dim] = cost
	}
	return out
}

func sameCosts(a, b map[Dimension]int64) bool {
	if len(a) != len(b) {
		return false
	}
	for dim, cost := range a {
		if b[dim] != cost {
			return false
		}
	}
	return true
}
