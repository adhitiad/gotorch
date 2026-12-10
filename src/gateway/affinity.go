package gateway

import "time"

// affinityRecord mencatat worker terakhir yang berhasil menjalankan satu
// sesi. Afinita adalah preferensi routing, bukan jaminan: ia hanya
// berlaku bila worker tersebut masih eligible (ready, lease segar,
// cocok) dan punya slot kosong. State KV/sesi di worker tidak pernah
// dimigrasi gateway; bila worker pergi, sesi di-routing ulang dan
// executor baru memulai dari prompt/transkrip request itu sendiri.
type affinityRecord struct {
	workerID string
	expires  time.Time
}

// affinityKey menamespacekan afinita sesi per tenant (T22.4):
// session ID dipilih klien, sehingga tanpa tenant, tenant lain
// yang menebak session ID yang sama dapat membajak afinita.
func affinityKey(tenantID, sessionID, modelID string) string {
	return tenantID + "\x00" + sessionID + "\x00" + modelID
}

// affinityWorkerLocked mengembalikan worker afinita yang masih berlaku
// untuk sesi+model, atau "" bila tidak ada/kedaluwarsa. Entry kedaluwarsa
// dihapus malas di sini. Dipanggil dengan r.mu terpegang.
func (r *Router) affinityWorkerLocked(tenantID, sessionID, modelID string) string {
	if sessionID == "" {
		return ""
	}
	key := affinityKey(tenantID, sessionID, modelID)
	rec, ok := r.affinity[key]
	if !ok {
		return ""
	}
	if !r.now().Before(rec.expires) {
		delete(r.affinity, key)
		for i, queued := range r.affinityOrder {
			if queued == key {
				r.affinityOrder = append(r.affinityOrder[:i], r.affinityOrder[i+1:]...)
				break
			}
		}
		return ""
	}
	return rec.workerID
}

// recordAffinityLocked mencatat keberhasilan eksekusi sebuah sesi ke
// worker tertentu dengan eviksi FIFO berbatas. Dipanggil hanya pada
// penyelesaian sukses. Dipanggil dengan r.mu terpegang.
func (r *Router) recordAffinityLocked(tenantID, sessionID, modelID, workerID string) {
	if sessionID == "" {
		return
	}
	key := affinityKey(tenantID, sessionID, modelID)
	if _, exists := r.affinity[key]; !exists {
		r.affinityOrder = append(r.affinityOrder, key)
	}
	r.affinity[key] = affinityRecord{workerID: workerID, expires: r.now().Add(r.cfg.AffinityTTL)}
	for len(r.affinity) > r.cfg.AffinityMaxEntries && len(r.affinityOrder) > 0 {
		oldest := r.affinityOrder[0]
		r.affinityOrder = r.affinityOrder[1:]
		if _, live := r.affinity[oldest]; live {
			delete(r.affinity, oldest)
		}
	}
}
