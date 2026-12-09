// Package metering mendefinisikan usage event berversi untuk
// multi-tenant governance (T22.3/P26-004): pengukuran token,
// waktu model, jumlah request, storage, dan resource terpilih
// yang selalu membawa provenance (measured, estimated, derived),
// sumber pengukuran, dan interval pengukuran.
//
// Paket ini hanya mendefinisikan bentuk event dan agregasi.
// Pengumpulan dilakukan Collector dengan dedup idempoten per
// (tenant, event ID) dan agregasi terbatas; ekspor memakai
// interface yang diimplementasikan aplikasi sendiri, tanpa
// payment processor atau vendor billing wajib.
package metering

import (
	"fmt"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

// CurrentSchemaVersion adalah versi skema event yang diterima
// writer dan reader paket ini.
const CurrentSchemaVersion = 1

const (
	maxEventIDBytes        = 128
	maxSourceBytes         = 64
	maxExtendedIDBytes     = 256
	maxAttributes          = 32
	maxAttributeValueBytes = 256
	maxInterval            = 366 * 24 * time.Hour
)

// Kind adalah variabel yang diukur satu usage event.
type Kind string

const (
	KindInputTokens  Kind = "input_tokens"
	KindOutputTokens Kind = "output_tokens"
	KindModelTime    Kind = "model_time"
	KindRequests     Kind = "requests"
	KindStorageBytes Kind = "storage_bytes"
	KindMemoryBytes  Kind = "memory_bytes"
	KindMappedBytes  Kind = "mapped_bytes"
	KindKVCacheBytes Kind = "kv_cache_bytes"
	KindQueueItems   Kind = "queue_items"
	KindDocuments    Kind = "documents"
	KindToolCalls    Kind = "tool_calls"
)

// Unit adalah satuan tetap satu Kind.
type Unit string

const (
	UnitTokens      Unit = "tokens"
	UnitCount       Unit = "count"
	UnitNanoseconds Unit = "ns"
	UnitBytes       Unit = "bytes"
)

// Unit mengembalikan satuan bawaan kind; ok=false bila kind tidak
// dikenal.
func (k Kind) Unit() (Unit, bool) {
	switch k {
	case KindInputTokens, KindOutputTokens:
		return UnitTokens, true
	case KindModelTime:
		return UnitNanoseconds, true
	case KindRequests, KindQueueItems, KindDocuments, KindToolCalls:
		return UnitCount, true
	case KindStorageBytes, KindMemoryBytes, KindMappedBytes, KindKVCacheBytes:
		return UnitBytes, true
	default:
		return "", false
	}
}

// Validate memeriksa kind dikenal.
func (k Kind) Validate() error {
	_, ok := k.Unit()
	if !ok {
		return fmt.Errorf("%w: unknown usage kind", errs.ErrInvalidArgument)
	}
	return nil
}

// AllKinds mengembalikan seluruh kind yang dikenal dalam urutan tetap.
func AllKinds() []Kind {
	return []Kind{
		KindInputTokens, KindOutputTokens, KindModelTime, KindRequests,
		KindStorageBytes, KindMemoryBytes, KindMappedBytes, KindKVCacheBytes,
		KindQueueItems, KindDocuments, KindToolCalls,
	}
}

// Provenance menandai asal nilai event. Konsumen tidak boleh
// mencampur provenance dalam satu total tanpa menandainya: agregasi
// paket ini selalu memisahkan measured, estimated, dan derived.
type Provenance string

const (
	// ProvenanceMeasured adalah nilai yang benar-benar diukur
	// (misalnya token hasil tokenizer atau durasi wall-clock model).
	ProvenanceMeasured Provenance = "measured"
	// ProvenanceEstimated adalah nilai estimasi sebelum pengukuran
	// tersedia (misalnya CostEstimate scheduler sebelum request jalan).
	ProvenanceEstimated Provenance = "estimated"
	// ProvenanceDerived adalah nilai turunan dari pengukuran lain
	// (misalnya total byte tersimpan dari inventaris revisi).
	ProvenanceDerived Provenance = "derived"
)

// Validate memeriksa provenance dikenal.
func (p Provenance) Validate() error {
	switch p {
	case ProvenanceMeasured, ProvenanceEstimated, ProvenanceDerived:
		return nil
	default:
		return fmt.Errorf("%w: unknown usage provenance", errs.ErrInvalidArgument)
	}
}

// Event adalah satu pengukuran usage yang berversi dan idempoten.
//
// EventID unik per tenant dan dibuat produsen pengukuran; pengiriman
// ulang event yang sama tidak boleh menaikkan total. Attributes
// adalah metadata terbatas dan tidak pernah boleh memuat prompt,
// isi dokumen, output, atau kredensial.
type Event struct {
	SchemaVersion int               `json:"schema_version"`
	EventID       string            `json:"event_id"`
	TenantID      identity.TenantID `json:"tenant_id"`
	PrincipalID   string            `json:"principal_id,omitempty"`
	Kind          Kind              `json:"kind"`
	Value         int64             `json:"value"`
	Unit          Unit              `json:"unit"`
	Provenance    Provenance        `json:"provenance"`
	Source        string            `json:"source"`
	IntervalStart time.Time         `json:"interval_start"`
	IntervalEnd   time.Time         `json:"interval_end"`
	OccurredAt    time.Time         `json:"occurred_at"`
	ModelID       string            `json:"model_id,omitempty"`
	ResourceID    string            `json:"resource_id,omitempty"`
	Attributes    map[string]string `json:"attributes,omitempty"`
}

// Validate memeriksa event lengkap dan aman untuk dicatat: skema
// dikenal, tenant jelas, satuan cocok dengan kind, provenance dan
// sumber valid, interval masuk akal, dan atribut terbatas.
func (e Event) Validate() error {
	if e.SchemaVersion != CurrentSchemaVersion {
		return fmt.Errorf("%w: unsupported usage event schema version", errs.ErrInvalidArgument)
	}
	if err := identity.ValidateID(e.EventID, "usage event ID", maxEventIDBytes); err != nil {
		return err
	}
	if err := e.TenantID.Validate(); err != nil {
		return err
	}
	if e.PrincipalID != "" {
		if err := identity.ValidateID(e.PrincipalID, "principal ID", maxEventIDBytes); err != nil {
			return err
		}
	}
	if err := e.Kind.Validate(); err != nil {
		return err
	}
	wantUnit, _ := e.Kind.Unit()
	if e.Unit != wantUnit {
		return fmt.Errorf("%w: usage event unit does not match its kind", errs.ErrInvalidArgument)
	}
	if e.Value < 0 {
		return fmt.Errorf("%w: usage event value must not be negative", errs.ErrInvalidArgument)
	}
	if err := e.Provenance.Validate(); err != nil {
		return err
	}
	if err := validateSource(e.Source); err != nil {
		return err
	}
	if e.IntervalStart.IsZero() || e.IntervalEnd.IsZero() {
		return fmt.Errorf("%w: usage event interval is required", errs.ErrInvalidArgument)
	}
	if e.IntervalEnd.Before(e.IntervalStart) {
		return fmt.Errorf("%w: usage event interval end precedes its start", errs.ErrInvalidArgument)
	}
	if e.IntervalEnd.Sub(e.IntervalStart) > maxInterval {
		return fmt.Errorf("%w: usage event interval is too long", errs.ErrInvalidArgument)
	}
	if e.OccurredAt.IsZero() {
		return fmt.Errorf("%w: usage event occurred-at time is required", errs.ErrInvalidArgument)
	}
	if e.ModelID != "" {
		if err := identity.ValidateID(e.ModelID, "model ID", maxExtendedIDBytes); err != nil {
			return err
		}
	}
	if e.ResourceID != "" {
		if err := identity.ValidateID(e.ResourceID, "resource ID", maxExtendedIDBytes); err != nil {
			return err
		}
	}
	return validateAttributes(e.Attributes)
}

// Clone mengembalikan salinan event dengan atribut tersalin.
func (e Event) Clone() Event {
	out := e
	if e.Attributes != nil {
		out.Attributes = make(map[string]string, len(e.Attributes))
		for k, v := range e.Attributes {
			out.Attributes[k] = v
		}
	}
	return out
}

func validateSource(source string) error {
	if len(source) == 0 || len(source) > maxSourceBytes {
		return fmt.Errorf("%w: usage event source must be between 1 and %d bytes", errs.ErrInvalidArgument, maxSourceBytes)
	}
	for i, r := range source {
		ok := r >= 'a' && r <= 'z' || r >= '0' && r <= '9' || r == '-' || r == '_' || r == '.'
		if !ok || (i == 0 && (r < 'a' || r > 'z')) {
			return fmt.Errorf("%w: usage event source contains invalid characters", errs.ErrInvalidArgument)
		}
	}
	return nil
}

func validateAttributes(attrs map[string]string) error {
	if len(attrs) > maxAttributes {
		return fmt.Errorf("%w: usage event attribute count exceeds %d", errs.ErrInvalidArgument, maxAttributes)
	}
	for key, value := range attrs {
		if err := identity.ValidateID(key, "attribute name", 64); err != nil {
			return err
		}
		if len(value) > maxAttributeValueBytes {
			return fmt.Errorf("%w: usage event attribute value exceeds %d bytes", errs.ErrInvalidArgument, maxAttributeValueBytes)
		}
		if !utf8.ValidString(value) {
			return fmt.Errorf("%w: usage event attribute value is not valid UTF-8", errs.ErrInvalidArgument)
		}
		for _, r := range value {
			if unicode.IsControl(r) {
				return fmt.Errorf("%w: usage event attribute value contains a control character", errs.ErrInvalidArgument)
			}
		}
	}
	return nil
}

// sameContent melaporkan dua event identik untuk dedup: replay yang
// sah harus sama persis, bukan hanya berbagi ID.
func sameContent(a, b Event) bool {
	if a.SchemaVersion != b.SchemaVersion || a.EventID != b.EventID ||
		a.TenantID != b.TenantID || a.PrincipalID != b.PrincipalID ||
		a.Kind != b.Kind || a.Value != b.Value || a.Unit != b.Unit ||
		a.Provenance != b.Provenance || a.Source != b.Source ||
		a.ModelID != b.ModelID || a.ResourceID != b.ResourceID {
		return false
	}
	if !a.IntervalStart.Equal(b.IntervalStart) || !a.IntervalEnd.Equal(b.IntervalEnd) || !a.OccurredAt.Equal(b.OccurredAt) {
		return false
	}
	if len(a.Attributes) != len(b.Attributes) {
		return false
	}
	for key, value := range a.Attributes {
		if b.Attributes[key] != value {
			return false
		}
	}
	return true
}
