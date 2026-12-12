package interop

import (
	"fmt"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// CompatibilityMatrixSchemaVersion adalah versi skema matriks kompatibilitas
// universal TASK_43 (T43.0). Matriks ini adalah lapisan bukti di atas
// adapter TASK_38 (format identitasnya menunjuk ArtifactFormatID yang sama),
// bukan registry adapter kedua: record menautkan kombinasi format ×
// arsitektur × dtype × kuantisasi × backend × platform ke level dukungan
// L0–L7 dengan bukti lokal yang dapat diaudit.
const CompatibilityMatrixSchemaVersion = 1

// InteropSupportLevel adalah tingkat dukungan bukti TASK_43 §3. Level yang
// lebih tinggi tidak pernah disimpulkan dari yang lebih rendah: L1
// parseability bukan L4 eksekusi.
type InteropSupportLevel int

const (
	InteropL0Detected InteropSupportLevel = iota
	InteropL1MetadataValidated
	InteropL2TensorDataLoaded
	InteropL3ModelAssembled
	InteropL4InferenceExecuted
	InteropL5ReferenceParity
	InteropL6OptimizedExecution
	InteropL7TrainingCompatible
)

func (l InteropSupportLevel) String() string {
	switch l {
	case InteropL0Detected:
		return "L0"
	case InteropL1MetadataValidated:
		return "L1"
	case InteropL2TensorDataLoaded:
		return "L2"
	case InteropL3ModelAssembled:
		return "L3"
	case InteropL4InferenceExecuted:
		return "L4"
	case InteropL5ReferenceParity:
		return "L5"
	case InteropL6OptimizedExecution:
		return "L6"
	case InteropL7TrainingCompatible:
		return "L7"
	default:
		return fmt.Sprintf("L%d", int(l))
	}
}

func (l InteropSupportLevel) Validate() error {
	if l < InteropL0Detected || l > InteropL7TrainingCompatible {
		return fmt.Errorf("%w: interoperability support level %d is outside L0..L7", errs.ErrInvalidArgument, int(l))
	}
	return nil
}

// CompatibilityEvidenceKind memisahkan jenis klaim bukti (T43.0 butir 4):
// fakta terukur dan paritas referensi adalah bukti; proyeksi dan kombinasi
// tak teruji tidak boleh membawa level terpasang.
type CompatibilityEvidenceKind string

const (
	CompatibilityEvidenceMeasured        CompatibilityEvidenceKind = "measured"
	CompatibilityEvidenceReferenceParity CompatibilityEvidenceKind = "reference-parity"
	CompatibilityEvidenceProjection      CompatibilityEvidenceKind = "projection"
	CompatibilityEvidenceUntested        CompatibilityEvidenceKind = "untested"
)

func (k CompatibilityEvidenceKind) Validate() error {
	switch k {
	case CompatibilityEvidenceMeasured, CompatibilityEvidenceReferenceParity,
		CompatibilityEvidenceProjection, CompatibilityEvidenceUntested:
		return nil
	default:
		return fmt.Errorf("%w: compatibility evidence kind %q is not measured/reference-parity/projection/untested", errs.ErrInvalidArgument, string(k))
	}
}

// CompatibilityRecord adalah satu kombinasi teruji pada matriks TASK_43.
// Setiap bidang merekam satu dimensi TASK_43 §2; Evidence berisi referensi
// lokal repo terurut (path test/dokumen, aturan yang sama dengan status
// adapter TASK_38). Record tanpa bukti tidak pernah menaikkan level.
type CompatibilityRecord struct {
	Format            ArtifactFormatID          `json:"format"`
	ProducerVersion   string                    `json:"producer_version"`
	Architecture      string                    `json:"architecture"`
	ModelRevision     string                    `json:"model_revision"`
	Tokenizer         string                    `json:"tokenizer"`
	TensorDType       string                    `json:"tensor_dtype"`
	Quantization      string                    `json:"quantization"`
	Backend           string                    `json:"backend"`
	Platform          string                    `json:"platform"`
	SupportLevel      InteropSupportLevel       `json:"support_level"`
	EvidenceKind      CompatibilityEvidenceKind `json:"evidence_kind"`
	Evidence          []string                  `json:"evidence"`
	UnsupportedReason string                    `json:"unsupported_reason,omitempty"`
	Limitations       string                    `json:"limitations"`
	ReviewDate        string                    `json:"review_date"`
	VerifiedAt        string                    `json:"verified_at_revision"`
}

func (r CompatibilityRecord) key() string {
	return strings.Join([]string{
		string(r.Format), r.ProducerVersion, r.Architecture, r.ModelRevision,
		r.TensorDType, r.Quantization, r.Backend, r.Platform,
	}, "\x00")
}

// Clone mengembalikan salinan record yang bebas alias slice.
func (r CompatibilityRecord) Clone() CompatibilityRecord {
	r.Evidence = append([]string(nil), r.Evidence...)
	return r
}

// Validate memeriksa satu record matriks: identitas format harus dikenal
// TASK_38, dimensi wajib terisi, level terpasang wajib memiliki bukti
// terukur/paritas referensi, dan bukti harus lokal terurut unik.
func (r CompatibilityRecord) Validate() error {
	if err := r.Format.Validate(); err != nil {
		return err
	}
	if _, ok := ArtifactFormatVersionRange(r.Format); !ok {
		return fmt.Errorf("%w: compatibility record format %q is not a known TASK_38 format", errs.ErrInvalidArgument, r.Format)
	}
	for _, field := range []struct {
		name  string
		value string
	}{
		{"producer_version", r.ProducerVersion},
		{"architecture", r.Architecture},
		{"model_revision", r.ModelRevision},
		{"tokenizer", r.Tokenizer},
		{"tensor_dtype", r.TensorDType},
		{"quantization", r.Quantization},
		{"backend", r.Backend},
		{"limitations", r.Limitations},
		{"verified_at_revision", r.VerifiedAt},
	} {
		if err := validateCompatibilityToken(field.value, "compatibility record "+field.name); err != nil {
			return err
		}
	}
	if !strings.Contains(r.Platform, "/") {
		return fmt.Errorf("%w: compatibility record platform %q must be GOOS/GOARCH", errs.ErrInvalidArgument, r.Platform)
	}
	if err := r.SupportLevel.Validate(); err != nil {
		return err
	}
	if err := r.EvidenceKind.Validate(); err != nil {
		return err
	}
	switch r.EvidenceKind {
	case CompatibilityEvidenceProjection, CompatibilityEvidenceUntested:
		if r.SupportLevel != InteropL0Detected {
			return fmt.Errorf("%w: compatibility record at %s has evidence kind %q; projections and untested combinations cannot carry elevated support", errs.ErrInvalidArgument, r.SupportLevel, r.EvidenceKind)
		}
		if r.UnsupportedReason == "" {
			return fmt.Errorf("%w: compatibility record at %s with kind %q requires an unsupported reason", errs.ErrInvalidArgument, r.SupportLevel, r.EvidenceKind)
		}
	default:
		if r.SupportLevel == InteropL0Detected && r.UnsupportedReason == "" && len(r.Evidence) == 0 {
			return fmt.Errorf("%w: compatibility record at L0 requires either evidence or an unsupported reason", errs.ErrInvalidArgument)
		}
		if r.SupportLevel >= InteropL1MetadataValidated && len(r.Evidence) == 0 {
			return fmt.Errorf("%w: compatibility record at %s requires evidence", errs.ErrInvalidArgument, r.SupportLevel)
		}
	}
	if len(r.Evidence) > 16 {
		return &ResourceLimitError{Limit: "compatibility_record_evidence", Actual: int64(len(r.Evidence)), Allowed: 16}
	}
	for i, evidence := range r.Evidence {
		if err := validateArtifactAdapterEvidence(evidence); err != nil {
			return err
		}
		if i > 0 && r.Evidence[i-1] >= evidence {
			return fmt.Errorf("%w: compatibility record evidence must be sorted and unique", errs.ErrInvalidArgument)
		}
	}
	if _, err := time.Parse("2006-01-02", r.ReviewDate); err != nil {
		return fmt.Errorf("%w: compatibility record review_date %q must be YYYY-MM-DD", errs.ErrInvalidArgument, r.ReviewDate)
	}
	return nil
}

func validateCompatibilityToken(value, label string) error {
	if err := validateArtifactContractString(value, 512, label, false); err != nil {
		return err
	}
	if strings.TrimSpace(value) != value {
		return fmt.Errorf("%w: %s has surrounding whitespace", errs.ErrInvalidArgument, label)
	}
	return nil
}

// CompatibilityMatrix adalah matriks kompatibilitas berversi skema dengan
// record terurut deterministik mengikuti kunci kombinasinya.
type CompatibilityMatrix struct {
	SchemaVersion int                   `json:"schema_version"`
	Records       []CompatibilityRecord `json:"records"`
}

// Validate memeriksa matriks secara keseluruhan: versi skema, setiap
// record, urutan deterministik, dan ketiadaan kunci duplikat.
func (m CompatibilityMatrix) Validate() error {
	if m.SchemaVersion != CompatibilityMatrixSchemaVersion {
		return fmt.Errorf("%w: compatibility matrix schema version %d, want %d", errs.ErrUnsupportedSerializationVersion, m.SchemaVersion, CompatibilityMatrixSchemaVersion)
	}
	if len(m.Records) == 0 {
		return fmt.Errorf("%w: compatibility matrix has no records", errs.ErrInvalidArgument)
	}
	for i := range m.Records {
		if err := m.Records[i].Validate(); err != nil {
			return fmt.Errorf("record %d: %w", i, err)
		}
		if i > 0 && m.Records[i-1].key() >= m.Records[i].key() {
			return fmt.Errorf("%w: compatibility matrix records must be sorted by combination key and unique", errs.ErrInvalidArgument)
		}
	}
	return nil
}

// Clone mengembalikan matriks salinan bebas alias.
func (m CompatibilityMatrix) Clone() CompatibilityMatrix {
	out := CompatibilityMatrix{SchemaVersion: m.SchemaVersion}
	out.Records = make([]CompatibilityRecord, len(m.Records))
	for i := range m.Records {
		out.Records[i] = m.Records[i].Clone()
	}
	return out
}
