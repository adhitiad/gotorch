// Package audit mendefinisikan audit record terstruktur untuk
// multi-tenant governance (T22.6/P26-007): keputusan otorisasi,
// penolakan kuota, akses artefak, autentikasi, dan tindakan
// administratif yang dapat direkonstruksi dari record terbatas
// yang terikat integritas (hash chain).
//
// Record tidak pernah memuat prompt, isi dokumen, output tool,
// secret, atau hash secret. Integritas bersifat tamper-evident
// terhadap isi dan urutan record yang dipertahankan; penjangkaran
// kepala rantai (Head) ke sistem eksternal adalah tanggung jawab
// aplikasi.
package audit

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

// CurrentSchemaVersion adalah versi skema audit record yang
// diterima store.
const CurrentSchemaVersion = 1

const (
	maxEventIDBytes     = 128
	maxActorIDBytes     = 128
	maxResourceIDBytes  = 256
	maxDetails          = 16
	maxDetailValueBytes = 256
	hashHexBytes        = 64
)

// ErrIntegrityMismatch dikembalikan Verify bila rantai hash tidak
// konsisten (isi diubah, record dihapus dari tengah, atau urutan
// diubah) pada record yang dipertahankan.
var ErrIntegrityMismatch = errors.New("gotorch: audit integrity mismatch")

// Category mengelompokkan audit record.
type Category string

const (
	CategoryAuthorization  Category = "authorization"
	CategoryAuthentication Category = "authentication"
	CategoryQuota          Category = "quota"
	CategoryArtifact       Category = "artifact"
	CategoryAdministrative Category = "administrative"
)

// Validate memeriksa kategori dikenal.
func (c Category) Validate() error {
	switch c {
	case CategoryAuthorization, CategoryAuthentication, CategoryQuota, CategoryArtifact, CategoryAdministrative:
		return nil
	default:
		return fmt.Errorf("%w: unknown audit category", errs.ErrInvalidArgument)
	}
}

// Outcome adalah hasil tercatat satu tindakan.
type Outcome string

const (
	OutcomeAllowed Outcome = "allowed"
	OutcomeDenied  Outcome = "denied"
	OutcomeSuccess Outcome = "success"
	OutcomeFailure Outcome = "failure"
)

// Validate memeriksa outcome dikenal.
func (o Outcome) Validate() error {
	switch o {
	case OutcomeAllowed, OutcomeDenied, OutcomeSuccess, OutcomeFailure:
		return nil
	default:
		return fmt.Errorf("%w: unknown audit outcome", errs.ErrInvalidArgument)
	}
}

// DecisionRef menunjuk keputusan policy yang menghasilkan record,
// cukup untuk menjelaskan keputusan tanpa membuka data terproteksi.
type DecisionRef struct {
	PolicyVersion int64  `json:"policy_version"`
	ReasonCode    string `json:"reason_code"`
	RuleIndex     int    `json:"rule_index"`
}

// Validate memeriksa referensi keputusan: reason code dikenal
// authz, version positif bila reason mengacu policy.
func (d DecisionRef) Validate() error {
	switch d.ReasonCode {
	case authz.ReasonAllow, authz.ReasonExplicitDeny, authz.ReasonNoAllowRule,
		authz.ReasonUnauthenticated, authz.ReasonExpired, authz.ReasonInvalidAction, authz.ReasonInvalidResource:
	default:
		return fmt.Errorf("%w: unknown audit decision reason", errs.ErrInvalidArgument)
	}
	if d.ReasonCode == authz.ReasonAllow || d.ReasonCode == authz.ReasonExplicitDeny || d.ReasonCode == authz.ReasonNoAllowRule {
		if d.PolicyVersion < 1 {
			return fmt.Errorf("%w: audit decision policy version must be positive", errs.ErrInvalidArgument)
		}
	}
	return nil
}

// ExplainDecision menghasilkan penjelasan satu kalimat dari
// referensi keputusan. Teks hanya memakai kode alasan tetap dan
// nomor versi/index rule; tidak pernah memuat nilai dari request,
// resource, atau principal.
func ExplainDecision(d DecisionRef) string {
	var text string
	switch d.ReasonCode {
	case authz.ReasonAllow:
		text = "allowed by policy rule"
	case authz.ReasonExplicitDeny:
		text = "denied by an explicit deny rule"
	case authz.ReasonNoAllowRule:
		text = "denied because no allow rule matched (deny by default)"
	case authz.ReasonUnauthenticated:
		text = "denied because the principal is missing or invalid"
	case authz.ReasonExpired:
		text = "denied because the principal is expired"
	case authz.ReasonInvalidAction:
		text = "denied because the action is invalid"
	case authz.ReasonInvalidResource:
		text = "denied because the resource is invalid"
	default:
		text = "denied for an unknown reason"
	}
	if d.PolicyVersion > 0 {
		return fmt.Sprintf("%s (policy version %d, rule %d)", text, d.PolicyVersion, d.RuleIndex)
	}
	return text
}

// Record adalah isi audit record sebelum store menetapkan
// sequence, hash rantai, dan (bila kosong) ID serta timestamp.
// SchemaVersion nol berarti versi saat ini.
type Record struct {
	SchemaVersion int                    `json:"schema_version"`
	EventID       string                 `json:"event_id,omitempty"`
	Timestamp     time.Time              `json:"timestamp"`
	TenantID      identity.TenantID      `json:"tenant_id,omitempty"`
	ActorKind     identity.PrincipalKind `json:"actor_kind,omitempty"`
	ActorID       string                 `json:"actor_id,omitempty"`
	Category      Category               `json:"category"`
	Action        authz.Action           `json:"action"`
	Outcome       Outcome                `json:"outcome"`
	ResourceKind  authz.ResourceKind     `json:"resource_kind,omitempty"`
	ResourceID    string                 `json:"resource_id,omitempty"`
	ModelID       string                 `json:"model_id,omitempty"`
	Decision      *DecisionRef           `json:"decision,omitempty"`
	Details       map[string]string      `json:"details,omitempty"`
}

// Validate memeriksa record dapat dicatat.
func (r Record) Validate() error {
	if r.SchemaVersion != 0 && r.SchemaVersion != CurrentSchemaVersion {
		return fmt.Errorf("%w: unsupported audit schema version", errs.ErrInvalidArgument)
	}
	if r.EventID != "" {
		if err := identity.ValidateID(r.EventID, "audit event ID", maxEventIDBytes); err != nil {
			return err
		}
	}
	if !r.TenantID.IsZero() {
		if err := r.TenantID.Validate(); err != nil {
			return err
		}
	}
	if r.ActorKind != "" {
		if err := r.ActorKind.Validate(); err != nil {
			return err
		}
	}
	if r.ActorID != "" {
		if err := identity.ValidateID(r.ActorID, "actor ID", maxActorIDBytes); err != nil {
			return err
		}
	}
	if err := r.Category.Validate(); err != nil {
		return err
	}
	if err := r.Action.Validate(); err != nil {
		return err
	}
	if err := r.Outcome.Validate(); err != nil {
		return err
	}
	if r.ResourceKind != "" {
		if err := r.ResourceKind.Validate(); err != nil {
			return err
		}
	}
	if r.ResourceID != "" {
		if err := identity.ValidateID(r.ResourceID, "resource ID", maxResourceIDBytes); err != nil {
			return err
		}
	}
	if r.ModelID != "" {
		if err := identity.ValidateID(r.ModelID, "model ID", maxResourceIDBytes); err != nil {
			return err
		}
	}
	if r.Decision != nil {
		if err := r.Decision.Validate(); err != nil {
			return err
		}
	}
	return validateDetails(r.Details)
}

// Clone mengembalikan salinan record dengan details tersalin.
func (r Record) Clone() Record {
	out := r
	if r.Decision != nil {
		decision := *r.Decision
		out.Decision = &decision
	}
	if r.Details != nil {
		out.Details = make(map[string]string, len(r.Details))
		for k, v := range r.Details {
			out.Details[k] = v
		}
	}
	return out
}

// Event adalah record tersimpan dengan sequence dan hash chain.
type Event struct {
	Record
	Sequence uint64 `json:"sequence"`
	PrevHash string `json:"prev_hash"`
	Hash     string `json:"hash"`
}

// Clone mengembalikan salinan event.
func (e Event) Clone() Event {
	out := e
	out.Record = e.Record.Clone()
	return out
}

// computeHash menghitung hash rantai satu event: SHA-256 atas
// encoding JSON kanonis yang sama yang digunakan ekspor, dengan
// field Hash dikosongkan. Field order struct deterministik dan
// peta details terurut oleh encoding/json.
func (e Event) computeHash() (string, error) {
	e.Hash = ""
	data, err := json.Marshal(e)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:]), nil
}

func validateDetails(details map[string]string) error {
	if len(details) > maxDetails {
		return fmt.Errorf("%w: audit detail count exceeds %d", errs.ErrInvalidArgument, maxDetails)
	}
	for key, value := range details {
		if err := identity.ValidateID(key, "detail name", 64); err != nil {
			return err
		}
		if len(value) > maxDetailValueBytes {
			return fmt.Errorf("%w: audit detail value exceeds %d bytes", errs.ErrInvalidArgument, maxDetailValueBytes)
		}
		if !utf8.ValidString(value) {
			return fmt.Errorf("%w: audit detail value is not valid UTF-8", errs.ErrInvalidArgument)
		}
		for _, r := range value {
			if unicode.IsControl(r) {
				return fmt.Errorf("%w: audit detail value contains a control character", errs.ErrInvalidArgument)
			}
		}
	}
	return nil
}
