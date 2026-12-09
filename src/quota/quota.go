// Package quota mendefinisikan anggaran resource per tenant untuk
// multi-tenant governance (T22.2/P26-003): budget request, concurrency,
// token, queue, memory, mapped storage, KV cache, document, dan tool
// yang ditegakkan lewat reservasi atomik multi-dimensi.
//
// Tenant selalu berasal dari principal terautentikasi di
// context.Context (src/identity), tidak pernah dari argumen string
// pemanggil. Reservasi bersifat transaksional: semua dimensi diperiksa
// dan dibebankan sebagai satu keputusan terkunci; kegagalan pada satu
// dimensi tidak membebankan dimensi lain. Pelepasan reservasi
// mengembalikan dimensi gauge; konsumsi window/rate tetap tercatat
// sampai window berakhir sehingga retry tidak dapat memutar ulang
// anggaran yang sama.
package quota

import (
	"errors"
	"fmt"
	"math"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

// ErrQuotaExceeded adalah sentinel untuk penolakan kuota. Error dari
// Manager juga mendukung errors.Is terhadap errs.ErrResourceExhausted
// agar pemetaan HTTP 429 di gateway tetap satu jalur.
var ErrQuotaExceeded = errors.New("gotorch: quota exceeded")

// Dimension adalah sumbu anggaran yang dapat dibatasi per tenant.
type Dimension string

const (
	// DimensionRequests adalah jumlah request dalam window/rate.
	DimensionRequests Dimension = "requests"
	// DimensionConcurrency adalah request yang sedang aktif (gauge).
	DimensionConcurrency Dimension = "concurrency"
	// DimensionTokens adalah token dalam window/rate.
	DimensionTokens Dimension = "tokens"
	// DimensionQueue adalah item antrean yang sedang menunggu (gauge).
	DimensionQueue Dimension = "queue"
	// DimensionMemoryBytes adalah byte memori heap/workspace (gauge).
	DimensionMemoryBytes Dimension = "memory_bytes"
	// DimensionMappedBytes adalah byte mapped storage (gauge).
	DimensionMappedBytes Dimension = "mapped_bytes"
	// DimensionKVCacheBytes adalah byte KV cache yang direservasi (gauge).
	DimensionKVCacheBytes Dimension = "kv_cache_bytes"
	// DimensionDocuments adalah dokumen tersimpan milik tenant (gauge).
	DimensionDocuments Dimension = "documents"
	// DimensionToolCalls adalah panggilan tool dalam window/rate.
	DimensionToolCalls Dimension = "tool_calls"
)

// AllDimensions mengembalikan seluruh dimensi yang dikenal dalam
// urutan tetap.
func AllDimensions() []Dimension {
	return []Dimension{
		DimensionRequests, DimensionConcurrency, DimensionTokens,
		DimensionQueue, DimensionMemoryBytes, DimensionMappedBytes,
		DimensionKVCacheBytes, DimensionDocuments, DimensionToolCalls,
	}
}

// Validate memeriksa dimensi dikenal.
func (d Dimension) Validate() error {
	switch d {
	case DimensionRequests, DimensionConcurrency, DimensionTokens,
		DimensionQueue, DimensionMemoryBytes, DimensionMappedBytes,
		DimensionKVCacheBytes, DimensionDocuments, DimensionToolCalls:
		return nil
	default:
		return fmt.Errorf("%w: unknown quota dimension", errs.ErrInvalidArgument)
	}
}

// DimensionLimit adalah batas satu dimensi. Semua field opsional dan
// penegakan bersifat AND: setiap mekanisme yang dikonfigurasi harus
// lolos. Nilai nol pada satu mekanisme berarti mekanisme itu tidak
// aktif. Batas nol total berarti dimensi tidak dibatasi.
type DimensionLimit struct {
	// MaxInFlight membatasi total biaya semua reservasi aktif (gauge).
	MaxInFlight int64
	// WindowLimit membatasi total biaya per window tetap.
	WindowLimit int64
	// Window adalah panjang window tetap; wajib positif bila
	// WindowLimit positif.
	Window time.Duration
	// RatePerSecond adalah laju isi ulang token bucket.
	RatePerSecond float64
	// Burst adalah kapasitas token bucket. Nol dengan RatePerSecond
	// positif berarti kapasitas sama dengan RatePerSecond (minimum 1).
	Burst int64
}

// Validate memeriksa limit tidak negatif dan konsisten.
func (l DimensionLimit) Validate() error {
	if l.MaxInFlight < 0 || l.WindowLimit < 0 || l.Burst < 0 {
		return fmt.Errorf("%w: quota limits must not be negative", errs.ErrInvalidArgument)
	}
	if l.Window < 0 {
		return fmt.Errorf("%w: quota window must not be negative", errs.ErrInvalidArgument)
	}
	if l.WindowLimit > 0 && l.Window <= 0 {
		return fmt.Errorf("%w: quota window is required when a window limit is set", errs.ErrInvalidArgument)
	}
	if math.IsNaN(l.RatePerSecond) || math.IsInf(l.RatePerSecond, 0) || l.RatePerSecond < 0 {
		return fmt.Errorf("%w: quota rate must be finite and non-negative", errs.ErrInvalidArgument)
	}
	return nil
}

// IsUnlimited melaporkan limit tanpa mekanisme aktif.
func (l DimensionLimit) IsUnlimited() bool {
	return l.MaxInFlight == 0 && l.WindowLimit == 0 && l.RatePerSecond == 0 && l.Burst == 0
}

// burstCapacity mengembalikan kapasitas token bucket efektif.
func (l DimensionLimit) burstCapacity() int64 {
	if l.Burst > 0 {
		return l.Burst
	}
	if l.RatePerSecond > 0 {
		burst := int64(l.RatePerSecond)
		if burst < 1 {
			burst = 1
		}
		return burst
	}
	return 0
}

// Budget adalah himpunan batas per dimensi untuk satu tenant.
// Dimensi tanpa entri tidak dibatasi oleh budget ini.
type Budget struct {
	Limits map[Dimension]DimensionLimit
}

// Validate memeriksa seluruh entri budget.
func (b Budget) Validate() error {
	if len(b.Limits) > len(AllDimensions()) {
		return fmt.Errorf("%w: quota budget has too many dimensions", errs.ErrInvalidArgument)
	}
	for dim, limit := range b.Limits {
		if err := dim.Validate(); err != nil {
			return err
		}
		if err := limit.Validate(); err != nil {
			return err
		}
	}
	return nil
}

// Clone mengembalikan salinan budget.
func (b Budget) Clone() Budget {
	out := Budget{}
	if b.Limits != nil {
		out.Limits = make(map[Dimension]DimensionLimit, len(b.Limits))
		for dim, limit := range b.Limits {
			out.Limits[dim] = limit
		}
	}
	return out
}

// Limit mengembalikan limit satu dimensi bila dikonfigurasi.
func (b Budget) Limit(d Dimension) (DimensionLimit, bool) {
	limit, ok := b.Limits[d]
	return limit, ok
}

// ExceededError melaporkan satu penolakan kuota. Pesan error hanya
// memuat nama dimensi tetap dan durasi; ID tenant tidak pernah
// dikutip di dalam teks.
type ExceededError struct {
	Tenant     identity.TenantID
	Dimension  Dimension
	Limit      int64
	RetryAfter time.Duration
	// Permanent berarti biaya yang diminta tidak akan pernah muat
	// (misalnya melebihi kapasitas burst); RetryAfter tidak dipakai.
	Permanent bool
}

// Error mengembalikan pesan generik tanpa nilai rahasia.
func (e *ExceededError) Error() string {
	if e.Permanent {
		return fmt.Sprintf("quota exceeded: dimension=%s permanent=true", e.Dimension)
	}
	return fmt.Sprintf("quota exceeded: dimension=%s retry_after=%s", e.Dimension, e.RetryAfter)
}

// Is mendukung errors.Is terhadap ErrQuotaExceeded dan
// errs.ErrResourceExhausted.
func (e *ExceededError) Is(target error) bool {
	return target == ErrQuotaExceeded || target == errs.ErrResourceExhausted
}
