package fleet

import (
	"errors"
	"fmt"
	"sort"
	"sync"
	"time"
)

// ErrQuarantineNotFound berarti instance tidak memiliki record karantina.
var ErrQuarantineNotFound = errors.New("gotorch: fleet quarantine record not found")

// QuarantineRecord adalah catatan karantina satu instance. Record
// mencakup episode karantina aktif saat ini: FirstSeen adalah awal
// episode aktif, Count adalah jumlah verdict karantina dalam episode
// ini, dan Reasons adalah kode alasan verdict terakhir. Record yang
// sudah di-Clear tetap disimpan (Active=false, ClearedAt terisi)
// sebagai jejak audit sampai aplikasi membuangnya di luar paket ini.
type QuarantineRecord struct {
	ClusterID  string    `json:"cluster_id"`
	GroupID    string    `json:"group_id"`
	InstanceID string    `json:"instance_id"`
	Reasons    []string  `json:"reasons"`
	FirstSeen  time.Time `json:"first_seen"`
	LastSeen   time.Time `json:"last_seen"`
	Count      uint64    `json:"count"`
	Active     bool      `json:"active"`
	ClearedAt  time.Time `json:"cleared_at,omitempty"`
}

// QuarantineLedger adalah ledger karantina in-memory per-proses.
// Karantina tidak pernah dicabut otomatis oleh verdict kompatibel
// berikutnya: instance yang dikarantina hanya kembali lewat Clear
// eksplisit (rekualifikasi yang diputuskan operator/lapisan atas,
// biasanya setelah worker diperbaiki dan enrollment/keadaan observed
// -nya segar). Ini disengaja asimetris: masuk karantina boleh otomatis
// dari bukti buruk, keluar karantina butuh keputusan eksplisit.
type QuarantineLedger struct {
	mu      sync.RWMutex
	records map[string]*QuarantineRecord
	now     func() time.Time
}

// NewQuarantineLedger membuat ledger kosong. now nil berarti time.Now.
func NewQuarantineLedger(now func() time.Time) *QuarantineLedger {
	if now == nil {
		now = time.Now
	}
	return &QuarantineLedger{records: make(map[string]*QuarantineRecord), now: now}
}

func quarantineKey(clusterID, groupID, instanceID string) string {
	return clusterID + "/" + groupID + "/" + instanceID
}

// RecordVerdict mencatat verdict karantina. Bila verdict tidak meminta
// karantina, fungsi mengembalikan false dan tidak mengubah ledger
// (khususnya tidak pernah mencabut karantina aktif secara otomatis).
// Bila instance sedang aktif dikarantina, episode yang sama diperbarui
// (LastSeen, Count, Reasons terakhir). Bila instance sebelumnya pernah
// di-Clear, episode aktif baru dimulai dengan FirstSeen baru.
func (l *QuarantineLedger) RecordVerdict(verdict CapabilityVerdict) (QuarantineRecord, bool) {
	if !verdict.Quarantine {
		return QuarantineRecord{}, false
	}
	now := l.now()
	key := quarantineKey(verdict.ClusterID, verdict.GroupID, verdict.InstanceID)
	l.mu.Lock()
	defer l.mu.Unlock()
	record, exists := l.records[key]
	if !exists || !record.Active {
		record = &QuarantineRecord{
			ClusterID: verdict.ClusterID, GroupID: verdict.GroupID, InstanceID: verdict.InstanceID,
			FirstSeen: now, Active: true,
		}
		l.records[key] = record
	}
	record.LastSeen = now
	record.Count++
	record.Reasons = append([]string(nil), verdict.Reasons...)
	record.ClearedAt = time.Time{}
	return cloneQuarantine(record), true
}

// Clear mengakhiri episode karantina aktif satu instance (rekualifikasi
// dinyatakan oleh pemanggil). Clear idempoten: instance yang sudah
// bersih mengembalikan record yang sama tanpa mengubah ClearedAt.
func (l *QuarantineLedger) Clear(clusterID, groupID, instanceID string) (QuarantineRecord, error) {
	key := quarantineKey(clusterID, groupID, instanceID)
	l.mu.Lock()
	defer l.mu.Unlock()
	record, ok := l.records[key]
	if !ok {
		return QuarantineRecord{}, fmt.Errorf("%w: instance %q in group %q cluster %q", ErrQuarantineNotFound, instanceID, groupID, clusterID)
	}
	if record.Active {
		record.Active = false
		record.ClearedAt = l.now()
	}
	return cloneQuarantine(record), nil
}

// Active melaporkan apakah instance sedang dalam episode karantina aktif.
func (l *QuarantineLedger) Active(clusterID, groupID, instanceID string) bool {
	l.mu.RLock()
	defer l.mu.RUnlock()
	record, ok := l.records[quarantineKey(clusterID, groupID, instanceID)]
	return ok && record.Active
}

// Record mengembalikan salinan record satu instance.
func (l *QuarantineLedger) Record(clusterID, groupID, instanceID string) (QuarantineRecord, bool) {
	l.mu.RLock()
	defer l.mu.RUnlock()
	record, ok := l.records[quarantineKey(clusterID, groupID, instanceID)]
	if !ok {
		return QuarantineRecord{}, false
	}
	return cloneQuarantine(record), true
}

// ActiveList mengembalikan semua episode aktif terurut deterministik.
func (l *QuarantineLedger) ActiveList() []QuarantineRecord {
	l.mu.RLock()
	out := make([]QuarantineRecord, 0)
	for _, record := range l.records {
		if record.Active {
			out = append(out, cloneQuarantine(record))
		}
	}
	l.mu.RUnlock()
	sort.Slice(out, func(i, j int) bool {
		if out[i].ClusterID != out[j].ClusterID {
			return out[i].ClusterID < out[j].ClusterID
		}
		if out[i].GroupID != out[j].GroupID {
			return out[i].GroupID < out[j].GroupID
		}
		return out[i].InstanceID < out[j].InstanceID
	})
	return out
}

func cloneQuarantine(r *QuarantineRecord) QuarantineRecord {
	out := *r
	out.Reasons = append([]string(nil), r.Reasons...)
	return out
}
