package quota

import (
	"time"

	"github.com/adhitiad/gotorch/src/identity"
)

type reservationState int

const (
	reservationActive reservationState = iota
	reservationReleased
	reservationExpired
)

// reservationCore adalah charge bersama satu reservasi. Retry dengan
// idempotency key yang sama mengembalikan handle ke core yang sama
// tanpa membebankan ulang dimensi window/rate.
type reservationCore struct {
	tenant    identity.TenantID
	costs     map[Dimension]int64
	expiresAt time.Time
	state     reservationState
	idemKey   string
	bypass    bool
}

// Reservation adalah bukti satu reservasi kuota tenant. Release
// idempoten dan aman untuk defer; pemanggil wajib melepas (atau
// membiarkan TTL kedaluwarsa sebagai backstop kegagalan proses).
type Reservation struct {
	mgr  *Manager
	core *reservationCore
}

// Release mengembalikan biaya dimensi gauge ke anggaran tenant.
// Konsumsi window dan token bucket tidak dikembalikan. Panggilan
// berulang tidak berpengaruh; pelepasan setelah kedaluwarsa juga
// tidak berpengaruh karena sweep sudah mengembalikan gauge.
func (r *Reservation) Release() {
	if r == nil || r.mgr == nil || r.core == nil {
		return
	}
	r.mgr.releaseCore(r.core)
}

// Done melaporkan reservasi sudah lepas atau kedaluwarsa.
func (r *Reservation) Done() bool {
	if r == nil || r.mgr == nil || r.core == nil {
		return true
	}
	r.mgr.mu.Lock()
	defer r.mgr.mu.Unlock()
	return r.core.state != reservationActive
}

// TenantID mengembalikan tenant pemilik reservasi.
func (r *Reservation) TenantID() identity.TenantID {
	if r == nil || r.core == nil {
		return ""
	}
	return r.core.tenant
}

// Costs mengembalikan salinan biaya reservasi per dimensi.
func (r *Reservation) Costs() map[Dimension]int64 {
	if r == nil || r.core == nil {
		return nil
	}
	out := make(map[Dimension]int64, len(r.core.costs))
	for dim, cost := range r.core.costs {
		out[dim] = cost
	}
	return out
}

// ExpiresAt mengembalikan batas lease reservasi. Reservasi aktif yang
// melewati batas ini dikembalikan otomatis oleh sweep Manager. Untuk
// reservasi yang sudah dilepas, nilai ini adalah batas retensi
// idempotency, bukan lease aktif.
func (r *Reservation) ExpiresAt() time.Time {
	if r == nil || r.mgr == nil || r.core == nil {
		return time.Time{}
	}
	r.mgr.mu.Lock()
	defer r.mgr.mu.Unlock()
	return r.core.expiresAt
}
