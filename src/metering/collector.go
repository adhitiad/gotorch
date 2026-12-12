package metering

import (
	"context"
	"fmt"
	"math"
	"sort"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

const (
	defaultMaxTrackedEvents = 16384
	defaultMaxAggregates    = 4096
	defaultBucket           = time.Hour
)

// Config mengonfigurasi Collector. Semua batas bersifat terbatas
// secara eksplisit; nol berarti default paket.
type Config struct {
	// MaxTrackedEvents membatasi event yang dipertahankan untuk
	// dedup dan ekspor. Nol berarti default (16384).
	MaxTrackedEvents int
	// MaxAggregates membatasi jumlah kunci agregat aktif. Nol
	// berarti default (4096). Agregat tertua (bucket paling awal
	// berdasarkan urutan masuk) digusur bila batas terlampaui;
	// ekspor berkala sebelum penggusuran adalah tanggung jawab
	// aplikasi.
	MaxAggregates int
	// Bucket adalah lebar bucket agregasi berbasis IntervalStart.
	// Nol berarti satu jam.
	Bucket time.Duration
}

// RecordResult melaporkan hasil satu Record.
type RecordResult struct {
	// Duplicate berarti event identik sudah pernah dicatat dan
	// tidak dihitung ulang.
	Duplicate bool
}

// CollectorStats adalah counter operasional collector.
type CollectorStats struct {
	Recorded          uint64
	Duplicates        uint64
	Conflicts         uint64
	TrackedEvents     int
	Aggregates        int
	EvictedAggregates uint64
}

// Aggregate adalah total terbatas satu kunci agregasi. Provenance
// selalu menjadi bagian kunci sehingga nilai measured, estimated,
// dan derived tidak pernah tercampur dalam satu total.
type Aggregate struct {
	TenantID    identity.TenantID `json:"tenant_id"`
	Kind        Kind              `json:"kind"`
	Unit        Unit              `json:"unit"`
	Provenance  Provenance        `json:"provenance"`
	Source      string            `json:"source"`
	ModelID     string            `json:"model_id,omitempty"`
	BucketStart time.Time         `json:"bucket_start"`
	BucketEnd   time.Time         `json:"bucket_end"`
	Total       int64             `json:"total"`
	Count       int64             `json:"count"`
	// Saturated menandai Total yang dijepit ke MaxInt64 karena overflow:
	// total agregat tidak lagi akurat dan tidak boleh diperlakukan
	// sebagai nilai billing yang sah.
	Saturated bool `json:"saturated,omitempty"`
}

type aggKey struct {
	tenant     identity.TenantID
	kind       Kind
	provenance Provenance
	source     string
	modelID    string
	bucket     time.Time
}

// Collector mencatat usage event dengan dedup idempoten dan
// agregasi terbatas. Aman untuk pemakaian bersamaan.
type Collector struct {
	mu            sync.Mutex
	maxTracked    int
	maxAggregates int
	bucket        time.Duration
	seen          map[string]*Event
	order         []string
	aggregates    map[aggKey]*Aggregate
	aggOrder      []aggKey
	recorded      uint64
	duplicates    uint64
	conflicts     uint64
	evictedAgg    uint64
}

// NewCollector membuat Collector tervalidasi.
func NewCollector(cfg Config) (*Collector, error) {
	if cfg.MaxTrackedEvents < 0 || cfg.MaxAggregates < 0 {
		return nil, fmt.Errorf("%w: metering bounds must not be negative", errs.ErrInvalidArgument)
	}
	if cfg.Bucket < 0 {
		return nil, fmt.Errorf("%w: metering bucket must not be negative", errs.ErrInvalidArgument)
	}
	maxTracked := cfg.MaxTrackedEvents
	if maxTracked == 0 {
		maxTracked = defaultMaxTrackedEvents
	}
	maxAggregates := cfg.MaxAggregates
	if maxAggregates == 0 {
		maxAggregates = defaultMaxAggregates
	}
	bucket := cfg.Bucket
	if bucket == 0 {
		bucket = defaultBucket
	}
	return &Collector{
		maxTracked:    maxTracked,
		maxAggregates: maxAggregates,
		bucket:        bucket,
		seen:          make(map[string]*Event),
		aggregates:    make(map[aggKey]*Aggregate),
	}, nil
}

// Record mencatat satu event. Replay identik dengan (tenant,
// event ID) yang sama mengembalikan Duplicate tanpa menghitung
// ulang; ID yang sama dengan isi berbeda ditolak sebagai konflik.
func (c *Collector) Record(ctx context.Context, ev Event) (RecordResult, error) {
	if ctx == nil {
		return RecordResult{}, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return RecordResult{}, fmt.Errorf("usage record: %w", err)
	}
	if err := ev.Validate(); err != nil {
		return RecordResult{}, err
	}
	key := string(ev.TenantID) + "\x00" + ev.EventID

	c.mu.Lock()
	defer c.mu.Unlock()
	if existing, ok := c.seen[key]; ok {
		if !sameContent(*existing, ev) {
			c.conflicts++
			return RecordResult{}, fmt.Errorf("%w: usage event ID reused with different content", errs.ErrInvalidArgument)
		}
		c.duplicates++
		return RecordResult{Duplicate: true}, nil
	}

	clone := ev.Clone()
	c.seen[key] = &clone
	c.order = append(c.order, key)
	c.evictTrackedLocked()
	c.addToAggregateLocked(ev)
	c.recorded++
	return RecordResult{}, nil
}

func (c *Collector) evictTrackedLocked() {
	for len(c.seen) > c.maxTracked && len(c.order) > 0 {
		oldest := c.order[0]
		c.order = c.order[1:]
		delete(c.seen, oldest)
	}
	if c.maxTracked <= int(^uint(0)>>1)/2 && len(c.order) > 2*c.maxTracked {
		kept := c.order[:0]
		for _, key := range c.order {
			if _, ok := c.seen[key]; ok {
				kept = append(kept, key)
			}
		}
		c.order = kept
	}
}

func (c *Collector) addToAggregateLocked(ev Event) {
	bucketStart := bucketStart(ev.IntervalStart, c.bucket)
	key := aggKey{
		tenant:     ev.TenantID,
		kind:       ev.Kind,
		provenance: ev.Provenance,
		source:     ev.Source,
		modelID:    ev.ModelID,
		bucket:     bucketStart,
	}
	agg, ok := c.aggregates[key]
	if !ok {
		unit, _ := ev.Kind.Unit()
		agg = &Aggregate{
			TenantID:    ev.TenantID,
			Kind:        ev.Kind,
			Unit:        unit,
			Provenance:  ev.Provenance,
			Source:      ev.Source,
			ModelID:     ev.ModelID,
			BucketStart: bucketStart,
			BucketEnd:   bucketStart.Add(c.bucket),
		}
		c.aggregates[key] = agg
		c.aggOrder = append(c.aggOrder, key)
		c.evictAggregatesLocked()
	}
	if ev.Value > math.MaxInt64-agg.Total {
		agg.Total = math.MaxInt64
		agg.Saturated = true
	} else {
		agg.Total += ev.Value
	}
	agg.Count++
}

func (c *Collector) evictAggregatesLocked() {
	for len(c.aggregates) > c.maxAggregates && len(c.aggOrder) > 0 {
		oldest := c.aggOrder[0]
		c.aggOrder = c.aggOrder[1:]
		if _, ok := c.aggregates[oldest]; ok {
			delete(c.aggregates, oldest)
			c.evictedAgg++
		}
	}
	if c.maxAggregates <= int(^uint(0)>>1)/2 && len(c.aggOrder) > 2*c.maxAggregates {
		kept := c.aggOrder[:0]
		for _, key := range c.aggOrder {
			if _, ok := c.aggregates[key]; ok {
				kept = append(kept, key)
			}
		}
		c.aggOrder = kept
	}
}

// Aggregates mengembalikan seluruh agregat aktif dalam urutan
// deterministik (tenant, kind, provenance, source, model, bucket).
func (c *Collector) Aggregates() []Aggregate {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]Aggregate, 0, len(c.aggregates))
	for _, agg := range c.aggregates {
		out = append(out, *agg)
	}
	sort.Slice(out, func(i, j int) bool {
		a, b := out[i], out[j]
		if a.TenantID != b.TenantID {
			return a.TenantID < b.TenantID
		}
		if a.Kind != b.Kind {
			return a.Kind < b.Kind
		}
		if a.Provenance != b.Provenance {
			return a.Provenance < b.Provenance
		}
		if a.Source != b.Source {
			return a.Source < b.Source
		}
		if a.ModelID != b.ModelID {
			return a.ModelID < b.ModelID
		}
		return a.BucketStart.Before(b.BucketStart)
	})
	return out
}

// Events mengembalikan event yang masih dipertahankan untuk dedup
// dalam urutan pertama kali dicatat.
func (c *Collector) Events() []Event {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]Event, 0, len(c.seen))
	for _, key := range c.order {
		if ev, ok := c.seen[key]; ok {
			out = append(out, ev.Clone())
		}
	}
	return out
}

// ForgetTenant menghapus event yang dipertahankan dan agregat
// satu tenant (offboarding tenant, T22.4) dan mengembalikan
// jumlah event dan agregat yang dihapus. Ini sengaja menghapus
// jejak accounting tenant tersebut; pemanggil yang membutuhkan
// retensi accounting harus mengekspor agregat lebih dulu.
func (c *Collector) ForgetTenant(tenant identity.TenantID) (eventsRemoved, aggregatesRemoved int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	prefix := string(tenant) + "\x00"
	for key := range c.seen {
		if len(key) > len(prefix) && key[:len(prefix)] == prefix {
			delete(c.seen, key)
			eventsRemoved++
		}
	}
	if eventsRemoved > 0 {
		kept := c.order[:0]
		for _, key := range c.order {
			if _, ok := c.seen[key]; ok {
				kept = append(kept, key)
			}
		}
		c.order = kept
	}
	for key := range c.aggregates {
		if key.tenant == tenant {
			delete(c.aggregates, key)
			aggregatesRemoved++
		}
	}
	if aggregatesRemoved > 0 {
		kept := c.aggOrder[:0]
		for _, key := range c.aggOrder {
			if _, ok := c.aggregates[key]; ok {
				kept = append(kept, key)
			}
		}
		c.aggOrder = kept
	}
	return eventsRemoved, aggregatesRemoved
}

// Stats mengembalikan counter collector.
func (c *Collector) Stats() CollectorStats {
	c.mu.Lock()
	defer c.mu.Unlock()
	return CollectorStats{
		Recorded:          c.recorded,
		Duplicates:        c.duplicates,
		Conflicts:         c.conflicts,
		TrackedEvents:     len(c.seen),
		Aggregates:        len(c.aggregates),
		EvictedAggregates: c.evictedAgg,
	}
}

// bucketStart menjepit waktu ke awal bucket. Truncate dipakai agar
// tidak bergantung pada UnixNano, yang overflow untuk waktu di luar
// rentang 1678-2262 dan dapat menggabungkan bucket yang berbeda.
func bucketStart(t time.Time, bucket time.Duration) time.Time {
	return t.Truncate(bucket).UTC()
}
