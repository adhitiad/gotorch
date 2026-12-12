package quota

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

// Usage adalah snapshot pemakaian satu tenant. Peta adalah salinan.
type Usage struct {
	TenantID identity.TenantID
	Gauge    map[Dimension]int64
	Window   map[Dimension]int64
}

type windowKey struct {
	dim         Dimension
	index       int64
	windowNanos int64
}

type bucketState struct {
	tokens float64
	last   time.Time
}

type tenantState struct {
	gauge   map[Dimension]int64
	windows map[windowKey]int64
	buckets map[Dimension]*bucketState
}

func newTenantState() *tenantState {
	return &tenantState{
		gauge:   make(map[Dimension]int64),
		windows: make(map[windowKey]int64),
		buckets: make(map[Dimension]*bucketState),
	}
}

// Manager menegakkan budget per tenant secara transaksional. Aman
// untuk pemakaian bersamaan. Semua pemeriksaan dan pembebanan satu
// reservasi terjadi dalam satu penguncian, sehingga tenant tidak
// WithReservation menjalankan fn dengan satu reservasi terpasang dan
// selalu melepasnya sesudahnya, termasuk saat fn gagal atau konteks
// dibatalkan. Biaya gauge dikembalikan pada kegagalan; konsumsi
// window tetap tercatat.
func (m *Manager) WithReservation(ctx context.Context, costs map[Dimension]int64, opts ReserveOptions, fn func(*Reservation) error) error {
	if fn == nil {
		return fmt.Errorf("%w: quota reservation function is required", errs.ErrInvalidArgument)
	}
	res, err := m.Reserve(ctx, costs, opts)
	if err != nil {
		return err
	}
	defer res.Release()
	return fn(res)
}

// Usage mengembalikan snapshot pemakaian tenant setelah sweep lease
// kedaluwarsa.
func (m *Manager) Usage(tenant identity.TenantID) Usage {
	m.mu.Lock()
	defer m.mu.Unlock()
	now := m.now()
	m.sweepLocked(now)
	out := Usage{TenantID: tenant, Gauge: map[Dimension]int64{}, Window: map[Dimension]int64{}}
	state := m.tenants[tenant]
	if state == nil {
		return out
	}
	for dim, value := range state.gauge {
		if value != 0 {
			out.Gauge[dim] = value
		}
	}
	budget := m.budgetFor(tenant)
	for dim, limit := range budget.Limits {
		if limit.WindowLimit > 0 {
			out.Window[dim] = state.windows[windowKeyFor(dim, limit.Window, now)]
		}
	}
	return out
}

// ForgetTenant menghapus seluruh state kuota satu tenant:
// gauge, window, bucket, reservasi aktif (ditandai kedaluwarsa),
// dan record idempotency. Ini adalah operasi offboarding tenant
// (T22.4); pemanggil admin/operator bertanggung jawab atas
// wewenang penghapusan di lapisan integrasi. Mengembalikan benar
// bila tenant memiliki state yang dihapus.
func (m *Manager) ForgetTenant(tenant identity.TenantID) bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	had := false
	if _, ok := m.tenants[tenant]; ok {
		had = true
		delete(m.tenants, tenant)
	}
	for core := range m.active {
		if core.tenant == tenant {
			core.state = reservationExpired
			delete(m.active, core)
			had = true
		}
	}
	for key, core := range m.idem {
		if core.tenant == tenant {
			delete(m.idem, key)
			had = true
		}
	}
	return had
}

func (m *Manager) authorizeOverride(ctx context.Context, tenant identity.TenantID) error {
	if m.engine == nil {
		return fmt.Errorf("%w: quota override requires a configured authz engine", errs.ErrUnauthorized)
	}
	res := authz.Resource{
		Kind:  authz.ResourceQuota,
		ID:    string(tenant),
		Owner: identity.ResourceOwner{TenantID: tenant},
	}
	return m.engine.AuthorizeContext(ctx, authz.ActionQuotaOverride, res)
}

func (m *Manager) stateForLocked(tenant identity.TenantID) *tenantState {
	state := m.tenants[tenant]
	if state == nil {
		state = newTenantState()
		m.tenants[tenant] = state
	}
	return state
}

func (m *Manager) releaseCore(core *reservationCore) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if core.state != reservationActive {
		return
	}
	m.freeGaugeLocked(core)
	core.state = reservationReleased
	delete(m.active, core)
	if core.idemKey != "" {
		// Record idempotency dipertahankan sampai retensi habis agar
		// pemakaian ulang kunci dengan biaya/opsi berbeda tetap terdeteksi.
		// Retry dengan biaya sama sesudah lepas membebankan ulang sebagai
		// reservasi baru (lihat Reserve), bukan mengembalikan handle Done.
		core.expiresAt = m.now().Add(m.idemRetention)
	}
}

func (m *Manager) freeGaugeLocked(core *reservationCore) {
	state := m.tenants[core.tenant]
	if state == nil {
		return
	}
	for dim, cost := range core.costs {
		state.gauge[dim] -= cost
		if state.gauge[dim] < 0 {
			state.gauge[dim] = 0
		}
	}
}

// sweepLocked mengembalikan lease aktif yang kedaluwarsa dan
// menghapus record idempotency yang sudah lewat masa retensinya.
func (m *Manager) sweepLocked(now time.Time) {
	for core := range m.active {
		if !now.Before(core.expiresAt) {
			m.freeGaugeLocked(core)
			core.state = reservationExpired
			delete(m.active, core)
			if core.idemKey != "" && m.idem[core.idemKey] == core {
				delete(m.idem, core.idemKey)
			}
		}
	}
	for key, core := range m.idem {
		if core.state != reservationActive && !now.Before(core.expiresAt) {
			delete(m.idem, key)
		}
	}
	for _, state := range m.tenants {
		for key := range state.windows {
			window := time.Duration(key.windowNanos)
			if key.index < windowIndex(window, now) {
				delete(state.windows, key)
			}
		}
	}
	// Pangkas tenant yang sudah kosong total agar peta tenants tidak
	// tumbuh seumur proses mengikuti tenant yang pernah aktif.
	for tenant, state := range m.tenants {
		if len(state.windows) > 0 || len(state.buckets) > 0 {
			continue
		}
		empty := true
		for _, value := range state.gauge {
			if value != 0 {
				empty = false
				break
			}
		}
		if empty {
			delete(m.tenants, tenant)
		}
	}
}

func windowIndex(window time.Duration, now time.Time) int64 {
	return now.UnixNano() / int64(window)
}

func windowKeyFor(dim Dimension, window time.Duration, now time.Time) windowKey {
	return windowKey{dim: dim, index: windowIndex(window, now), windowNanos: int64(window)}
}

func timeUntilNextWindow(window time.Duration, now time.Time) time.Duration {
	remaining := int64(window) - (now.UnixNano() % int64(window))
	if remaining < 0 {
		remaining += int64(window)
	}
	return time.Duration(remaining)
}
