// Package registry: manifest model versioned untuk lifecycle artefak P23.
// Manifest ini mendeskripsikan identitas, revisi immutable, kebutuhan runtime,
// dan provenance artefak. Manifest bukan bukti eksekusi; resolver/runtime yang
// menentukan kompatibilitas aktual.
package registry

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"

	"github.com/adhitiad/gotorch/src/errs"
)

const (
	// ModelManifestSchemaVersion adalah versi skema manifest model P23.
	ModelManifestSchemaVersion = 1
	// MaxManifestFileBytes adalah batas default ukuran file manifest.
	MaxManifestFileBytes int64 = 1 << 20
	// MaxTensorFiles membatasi jumlah file tensor/artefak model.
	MaxTensorFiles = 256
	// MaxDTypes membatasi jumlah dtype yang dideklarasikan.
	MaxDTypes = 16
	// MaxQuantizations membatasi jumlah deklarasi quantization.
	MaxQuantizations = 16
	// MaxAdapterDeps membatasi jumlah dependensi adapter.
	MaxAdapterDeps = 32
	// MaxRuntimeReqs membatasi jumlah requirement runtime.
	MaxRuntimeReqs = 32
	// MaxOperators membatasi jumlah operator yang dideklarasikan.
	MaxOperators = 256
	// MaxContextBytes membatasi panjang field konteks string.
	MaxContextBytes = 128
	// MaxPublisherBytes membatasi panjang publisher.
	MaxPublisherBytes = 128
	// MaxSourceURLBytes membatasi panjang URL/sumber.
	MaxSourceURLBytes = 512
	// MaxLicenseIDBytes membatasi panjang identifier lisensi.
	MaxLicenseIDBytes = 128
	// MaxDigestBytes membatasi panjang digest.
	MaxDigestBytes = 128
	// MaxFormatBytes membatasi panjang format.
	MaxFormatBytes = 64
)

// ManifestStatus menyatakan status dukungan deklaratif manifest.
type ManifestStatus string

const (
	ManifestStatusSupported    ManifestStatus = "supported"
	ManifestStatusExperimental ManifestStatus = "experimental"
	ManifestStatusUnsupported  ManifestStatus = "unsupported"
	ManifestStatusDeprecated   ManifestStatus = "deprecated"
)

// Validate memeriksa status manifest.

// ModelIdentity adalah identitas model yang stabil.
type ModelIdentity struct {
	Name   string `json:"name"`
	Family string `json:"family,omitempty"`
}

// Validate memeriksa identitas model.

// ManifestTensorFile mendeskripsikan satu file tensor/komponen model.
type ManifestTensorFile struct {
	Name   string `json:"name"`
	Path   string `json:"path"`
	Digest string `json:"digest"`
	Size   int64  `json:"size_bytes"`
	Format string `json:"format"`
	Role   string `json:"role,omitempty"`
}

// Validate memeriksa file tensor.

// ManifestArchitecture mendeskripsikan arsitektur model.
type ManifestArchitecture struct {
	Name    string `json:"name"`
	Variant string `json:"variant,omitempty"`
}

// Validate memeriksa arsitektur.

// ManifestTokenizer mendeskripsikan tokenizer yang dibutuhkan.
type ManifestTokenizer struct {
	Type     string   `json:"type"`
	Config   string   `json:"config,omitempty"`
	Files    []string `json:"files,omitempty"`
	Digest   string   `json:"digest,omitempty"`
	Required bool     `json:"required"`
}

// Validate memeriksa tokenizer.

// ManifestQuantization mendeskripsikan satu skema quantization.
type ManifestQuantization struct {
	Method  string `json:"method"`
	Bits    int    `json:"bits"`
	Group   int    `json:"group_size,omitempty"`
	Weight  string `json:"weight_dtype,omitempty"`
	Compute string `json:"compute_dtype,omitempty"`
}

// Validate memeriksa deklarasi quantization.

// ManifestAdapterDependency mendeskripsikan dependensi adapter (mis. LoRA).
type ManifestAdapterDependency struct {
	Name     string `json:"name"`
	Type     string `json:"type"`
	Revision string `json:"revision,omitempty"`
	Digest   string `json:"digest,omitempty"`
	Required bool   `json:"required"`
}

// Validate memeriksa dependensi adapter.

// ManifestContextLimits mendeskripsikan batas konteks model.
type ManifestContextLimits struct {
	MaxContextTokens int `json:"max_context_tokens,omitempty"`
	MaxBatchTokens   int `json:"max_batch_tokens,omitempty"`
	MaxBatchSize     int `json:"max_batch_size,omitempty"`
}

// Validate memeriksa batas konteks.

// ManifestRuntimeRequirements mendeskripsikan kebutuhan runtime minimum.
type ManifestRuntimeRequirements struct {
	MinRuntimeVersion string   `json:"min_runtime_version,omitempty"`
	RequiredOps       []string `json:"required_ops,omitempty"`
	RequiredFeatures  []string `json:"required_features,omitempty"`
}

// Validate memeriksa kebutuhan runtime.

// ManifestSource mendeskripsikan asal artefak.
type ManifestSource struct {
	Publisher string `json:"publisher,omitempty"`
	URL       string `json:"url,omitempty"`
	Commit    string `json:"commit,omitempty"`
}

// Validate memeriksa sumber.

// ManifestProvenance mendeskripsikan provenance/verifikasi.
type ManifestProvenance struct {
	CreatedAt        string `json:"created_at,omitempty"`
	Builder          string `json:"builder,omitempty"`
	SourceDigest     string `json:"source_digest,omitempty"`
	Signature        string `json:"signature,omitempty"`
	SignatureKeyID   string `json:"signature_key_id,omitempty"`
	VerificationNote string `json:"verification_note,omitempty"`
}

// Validate memeriksa provenance.

// ModelManifest adalah manifest model versioned untuk registry P23.
// Field wajib: schema_version, model, revision, artifacts, architecture, status.
type ModelManifest struct {
	SchemaVersion       int                         `json:"schema_version"`
	Model               ModelIdentity               `json:"model"`
	Revision            string                      `json:"revision"`
	Artifacts           []ManifestTensorFile        `json:"artifacts"`
	Architecture        ManifestArchitecture        `json:"architecture"`
	Tokenizer           ManifestTokenizer           `json:"tokenizer,omitempty"`
	DTypes              []string                    `json:"dtypes,omitempty"`
	Quantization        []ManifestQuantization      `json:"quantization,omitempty"`
	AdapterDependencies []ManifestAdapterDependency `json:"adapter_dependencies,omitempty"`
	Context             ManifestContextLimits       `json:"context,omitempty"`
	Runtime             ManifestRuntimeRequirements `json:"runtime_requirements,omitempty"`
	License             string                      `json:"license,omitempty"`
	Source              ManifestSource              `json:"source,omitempty"`
	Provenance          ManifestProvenance          `json:"provenance,omitempty"`
	Status              ManifestStatus              `json:"status"`
}

// Clone mengembalikan salinan bebas alias.
func (m ModelManifest) Clone() ModelManifest {
	m.Artifacts = append([]ManifestTensorFile(nil), m.Artifacts...)
	m.Tokenizer.Files = append([]string(nil), m.Tokenizer.Files...)
	m.DTypes = append([]string(nil), m.DTypes...)
	m.Quantization = append([]ManifestQuantization(nil), m.Quantization...)
	m.AdapterDependencies = append([]ManifestAdapterDependency(nil), m.AdapterDependencies...)
	m.Runtime.RequiredOps = append([]string(nil), m.Runtime.RequiredOps...)
	m.Runtime.RequiredFeatures = append([]string(nil), m.Runtime.RequiredFeatures...)
	return m
}

// Validate memeriksa semua field wajib dan konsistensi manifest.

// ParseModelManifest mengurai manifest model dengan field tertutup.
func ParseModelManifest(data []byte, maxBytes int64) (*ModelManifest, error) {
	if maxBytes <= 0 {
		maxBytes = MaxManifestFileBytes
	}
	if int64(len(data)) > maxBytes {
		return nil, fmt.Errorf("%w: model manifest exceeds %d bytes", errs.ErrInvalidArgument, maxBytes)
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var m ModelManifest
	if err := dec.Decode(&m); err != nil {
		return nil, fmt.Errorf("%w: model manifest: %v", errs.ErrInvalidSerialization, err)
	}
	if err := dec.Decode(&struct{}{}); err != io.EOF {
		if err == nil {
			return nil, fmt.Errorf("%w: model manifest has trailing data", errs.ErrInvalidSerialization)
		}
		return nil, fmt.Errorf("%w: model manifest: %v", errs.ErrInvalidSerialization, err)
	}
	if err := m.Validate(); err != nil {
		return nil, err
	}
	out := m.Clone()
	return &out, nil
}

// MarshalModelManifest mengenkode manifest yang sudah tervalidasi.
func MarshalModelManifest(m *ModelManifest) ([]byte, error) {
	if err := m.Validate(); err != nil {
		return nil, err
	}
	out, err := json.MarshalIndent(m.Clone(), "", "  ")
	if err != nil {
		return nil, fmt.Errorf("marshal model manifest: %w", err)
	}
	return append(out, '\n'), nil
}
