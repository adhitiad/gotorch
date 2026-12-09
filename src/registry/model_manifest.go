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
	// ModelManifestSchemaVersion adalah versi skema manifest model yang
	// diterbitkan saat ini. Versi 2 menambahkan field interchange
	// opsional (skema tensor, persyaratan operator beropset, metadata
	// tokenizer lanjutan, dan laporan konversi); field lama tidak berubah
	// makna atau nama JSON-nya.
	ModelManifestSchemaVersion = 2
	// ModelManifestSchemaVersionV1 adalah versi skema legacy yang tetap
	// dapat dibaca dan divalidasi. Manifest v1 yang membawa field
	// interchange v2 ditolak secara eksplisit oleh Validate.
	ModelManifestSchemaVersionV1 = 1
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
	// MaxTensorSchemas membatasi jumlah deskripsi skema tensor.
	MaxTensorSchemas = 4096
	// MaxTensorRank membatasi rank skema tensor yang dideklarasikan.
	MaxTensorRank = 16
	// MaxTensorSchemaDimension membatasi satu dimensi skema tensor,
	// sama seperti batas dimensi protokol adapterproto. Dimensi tunggal
	// raksasa yang lolos cek overflow numel tetap tidak masuk akal
	// sebagai deklarasi artefak dan ditolak di sini.
	MaxTensorSchemaDimension = int64(1) << 31
	// MaxSpecialTokens membatasi jumlah special token tokenizer.
	MaxSpecialTokens = 1024
	// MaxOperatorRequirements membatasi jumlah persyaratan operator.
	MaxOperatorRequirements = 256
	// MaxConversionDropped membatasi jumlah nama field yang dilaporkan
	// hilang pada laporan konversi.
	MaxConversionDropped = 256
	// MaxConversionWarnings membatasi jumlah peringatan konversi.
	MaxConversionWarnings = 64
)

// ModelManifestFileName adalah nama berkas manifest registry yang ditulis
// import lokal/remote ke direktori model hasil publikasi. Nama ini
// sengaja berbeda dari berkas manifest bundle interop
// (model-manifest.json) agar kedua jenis manifest dapat hidup berdampingan
// tanpa tertukar oleh verifikasi registry.
const ModelManifestFileName = "registry-manifest.json"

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
	// VocabularyDigest adalah identitas kosakata tokenizer berbentuk
	// "sha256:<64 hex lowercase>". Kosong berarti tidak dinyatakan;
	// field interchange (skema v2).
	VocabularyDigest string `json:"vocabulary_digest,omitempty"`
	// VocabularySize adalah ukuran kosakata yang dinyatakan produser;
	// nol berarti tidak dinyatakan (skema v2).
	VocabularySize int64 `json:"vocabulary_size,omitempty"`
	// SpecialTokens memetakan nama special token ke ID-nya. ID harus
	// unik dan, bila VocabularySize dinyatakan, lebih kecil daripadanya
	// (skema v2).
	SpecialTokens map[string]int64 `json:"special_tokens,omitempty"`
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

// ManifestTensorSchema mendeskripsikan satu tensor artefak secara
// struktural: nama, shape, dtype dalam kosakata format produser, dan
// layout yang dinyatakan ("contiguous"/"strided", kosong berarti tidak
// dinyatakan). Skema tensor adalah deklarasi, bukan bukti bahwa loader
// mendukung kombinasi tersebut; dukungan ditentukan loader/resolver
// format yang bersangkutan. Field interchange (skema v2).
type ManifestTensorSchema struct {
	Name   string  `json:"name"`
	Shape  []int64 `json:"shape"`
	DType  string  `json:"dtype"`
	Layout string  `json:"layout,omitempty"`
}

// ManifestOperatorRequirement mendeskripsikan satu kebutuhan operator
// beserta domain dan opset minimumnya. Opset nol berarti tidak ada
// batas opset yang dinyatakan. Field interchange (skema v2), melengkapi
// Runtime.RequiredOps yang hanya membawa nama.
type ManifestOperatorRequirement struct {
	Name   string `json:"name"`
	Domain string `json:"domain,omitempty"`
	Opset  int    `json:"opset,omitempty"`
}

// ManifestConversionReport adalah laporan konversi produser untuk
// artefak ini. Laporan adalah klaim produser yang divalidasi secara
// struktural; field yang hilang selama konversi wajib tercatat di
// DroppedFields agar kehilangan tidak pernah diam-diam. Field
// interchange (skema v2).
type ManifestConversionReport struct {
	// Tool adalah identitas alat konversi produser.
	Tool string `json:"tool"`
	// SourceFormat adalah format sumber sebelum konversi.
	SourceFormat string `json:"source_format"`
	// TargetFormat adalah format artefak hasil konversi ini.
	TargetFormat string `json:"target_format"`
	// DroppedFields adalah nama field metadata yang hilang selama
	// konversi, terurut unik.
	DroppedFields []string `json:"dropped_fields,omitempty"`
	// Warnings adalah peringatan produser yang berbatas dan terurut unik.
	Warnings []string `json:"warnings,omitempty"`
}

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

// ModelManifest adalah manifest model versioned untuk registry.
//
// Skema 1 (legacy, tetap dapat dibaca) hanya memuat field asli. Skema 2
// (saat ini) menambahkan field interchange opsional TensorSchemas,
// OperatorRequirements, dan Conversion, serta metadata tokenizer
// lanjutan. Field wajib pada kedua versi: schema_version, model,
// revision, artifacts, architecture, status.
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
	// TensorSchemas adalah deskripsi struktural tensor artefak (skema v2).
	TensorSchemas []ManifestTensorSchema `json:"tensor_schemas,omitempty"`
	// OperatorRequirements adalah kebutuhan operator beropset (skema v2).
	OperatorRequirements []ManifestOperatorRequirement `json:"operator_requirements,omitempty"`
	// Conversion adalah laporan konversi produser (skema v2).
	Conversion *ManifestConversionReport `json:"conversion,omitempty"`
}

// Clone mengembalikan salinan bebas alias.
func (m ModelManifest) Clone() ModelManifest {
	m.Artifacts = append([]ManifestTensorFile(nil), m.Artifacts...)
	m.Tokenizer.Files = append([]string(nil), m.Tokenizer.Files...)
	if m.Tokenizer.SpecialTokens != nil {
		tokens := make(map[string]int64, len(m.Tokenizer.SpecialTokens))
		for name, id := range m.Tokenizer.SpecialTokens {
			tokens[name] = id
		}
		m.Tokenizer.SpecialTokens = tokens
	}
	m.DTypes = append([]string(nil), m.DTypes...)
	m.Quantization = append([]ManifestQuantization(nil), m.Quantization...)
	m.AdapterDependencies = append([]ManifestAdapterDependency(nil), m.AdapterDependencies...)
	m.Runtime.RequiredOps = append([]string(nil), m.Runtime.RequiredOps...)
	m.Runtime.RequiredFeatures = append([]string(nil), m.Runtime.RequiredFeatures...)
	m.TensorSchemas = cloneTensorSchemas(m.TensorSchemas)
	m.OperatorRequirements = append([]ManifestOperatorRequirement(nil), m.OperatorRequirements...)
	if m.Conversion != nil {
		report := *m.Conversion
		report.DroppedFields = append([]string(nil), m.Conversion.DroppedFields...)
		report.Warnings = append([]string(nil), m.Conversion.Warnings...)
		m.Conversion = &report
	}
	return m
}

func cloneTensorSchemas(schemas []ManifestTensorSchema) []ManifestTensorSchema {
	if schemas == nil {
		return nil
	}
	out := make([]ManifestTensorSchema, len(schemas))
	for i, schema := range schemas {
		schema.Shape = append([]int64(nil), schema.Shape...)
		out[i] = schema
	}
	return out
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
