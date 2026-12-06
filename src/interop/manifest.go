package interop

import (
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

const (
	// ManifestVersion adalah versi kontrak manifest kompatibilitas model.
	// Versi 2 menambahkan field opsional tokenizer.vocabulary_digest;
	// manifest versi 1 tidak lagi diterima.
	ManifestVersion uint32 = 2
	// ManifestFileName adalah nama berkas manifest yang dikenal.
	ManifestFileName = "compatibility.manifest.json"
)

// ManifestDimension adalah satu dimensi bukti parity yang dicakup manifest.
type ManifestDimension string

const (
	ManifestConfig    ManifestDimension = "config"
	ManifestTokenizer ManifestDimension = "tokenizer"
	ManifestWeights   ManifestDimension = "weights"
	ManifestDType     ManifestDimension = "dtype"
	ManifestInference ManifestDimension = "inference"
)

var manifestDimensions = []ManifestDimension{
	ManifestConfig, ManifestTokenizer, ManifestWeights, ManifestDType, ManifestInference,
}

// Validate memeriksa apakah dimensi termasuk daftar tertutup.
func (d ManifestDimension) Validate() error {
	for _, known := range manifestDimensions {
		if d == known {
			return nil
		}
	}
	return fmt.Errorf("%w: unknown manifest dimension %q", errs.ErrUnsupportedOperation, d)
}

// ManifestLayout menjelaskan tata letak berkas bobot.
type ManifestLayout string

const (
	ManifestLayoutSingle  ManifestLayout = "single"
	ManifestLayoutSharded ManifestLayout = "sharded"
)

// Validate memeriksa apakah tata letak dikenal.
func (l ManifestLayout) Validate() error {
	switch l {
	case ManifestLayoutSingle, ManifestLayoutSharded:
		return nil
	default:
		return fmt.Errorf("%w: unknown manifest weight layout %q", errs.ErrInvalidArgument, l)
	}
}

// ManifestLimits membatasi alokasi saat mengurai dan memverifikasi manifest.
type ManifestLimits struct {
	MaxFileBytes    int64 `json:"max_file_bytes"`
	MaxFixtureBytes int64 `json:"max_fixture_bytes"`
	MaxObjectFields int   `json:"max_object_fields"`
	MaxArrayItems   int   `json:"max_array_items"`
	MaxStringBytes  int   `json:"max_string_bytes"`
	MaxDepth        int   `json:"max_depth"`
	MaxDTypes       int   `json:"max_dtypes"`
	MaxOperations   int   `json:"max_operations"`
	MaxAssets       int   `json:"max_assets"`
	MaxFixtures     int   `json:"max_fixtures"`
}

// DefaultManifestLimits mengembalikan batas konservatif untuk manifest lokal.
func DefaultManifestLimits() ManifestLimits {
	return ManifestLimits{
		MaxFileBytes:    1 << 20,
		MaxFixtureBytes: 1 << 24,
		MaxObjectFields: 16,
		MaxArrayItems:   64,
		MaxStringBytes:  4096,
		MaxDepth:        6,
		MaxDTypes:       64,
		MaxOperations:   64,
		MaxAssets:       16,
		MaxFixtures:     16,
	}
}

// Validate memeriksa bahwa semua batas manifest positif.
func (l ManifestLimits) Validate() error {
	if l.MaxFileBytes <= 0 || l.MaxFixtureBytes <= 0 ||
		l.MaxFileBytes >= maxSafetensorsInt64 || l.MaxFixtureBytes >= maxSafetensorsInt64 {
		return fmt.Errorf("%w: manifest byte limits are invalid", errs.ErrInvalidArgument)
	}
	if l.MaxObjectFields <= 0 || l.MaxArrayItems <= 0 || l.MaxStringBytes <= 0 ||
		l.MaxDepth < 4 || l.MaxDTypes <= 0 || l.MaxOperations <= 0 ||
		l.MaxAssets <= 0 || l.MaxFixtures < 0 {
		return fmt.Errorf("%w: manifest count limits are invalid", errs.ErrInvalidArgument)
	}
	return nil
}

// ManifestConfigArtifact mengidentifikasi kontrak metadata/config yang dipakai.
type ManifestConfigArtifact struct {
	Format  Format
	Version uint32
}

// ManifestTokenizerArtifact mengidentifikasi aset tokenizer yang dikenal.
type ManifestTokenizerArtifact struct {
	Format Format
	Assets []string
	// VocabularyDigest adalah identitas kosakata opsional berbentuk
	// "sha256:<64 hex lowercase>" (lihat data.ComputeVocabularyDigest).
	// Kosong berarti tidak dinyatakan.
	VocabularyDigest string
}

// ManifestWeightsArtifact mengidentifikasi tata letak bobot yang dimuat.
type ManifestWeightsArtifact struct {
	Format       Format
	Layout       ManifestLayout
	IndexVersion uint32
}

// ManifestDTypeEntry merujuk satu entri pada matriks dtype global.
type ManifestDTypeEntry struct {
	Format Format
	Name   string
}

// ManifestOperation merujuk satu entri pada matriks operator global.
type ManifestOperation struct {
	Name  string
	Opset int64
}

// ManifestParity mencatat dimensi mana yang memiliki fixture terverifikasi.
type ManifestParity struct {
	Config    bool
	Tokenizer bool
	Weights   bool
	DType     bool
	Inference bool
}

// Has melaporkan apakah dimensi memiliki bukti parity.
func (p ManifestParity) Has(dimension ManifestDimension) bool {
	switch dimension {
	case ManifestConfig:
		return p.Config
	case ManifestTokenizer:
		return p.Tokenizer
	case ManifestWeights:
		return p.Weights
	case ManifestDType:
		return p.DType
	case ManifestInference:
		return p.Inference
	default:
		return false
	}
}

// ManifestFixture mengikat satu berkas fixture ke digest SHA-256-nya.
type ManifestFixture struct {
	Dimension ManifestDimension
	Path      string
	Digest    string
}

// ModelCompatibilityManifest adalah deklarasi tervalidasi untuk satu arsitektur
// dan tata letak artifact. Manifest tidak membangun model atau menjalankan inferensi.
type ModelCompatibilityManifest struct {
	Version       uint32
	MatrixVersion uint32
	Architecture  string
	Status        SupportStatus
	Config        ManifestConfigArtifact
	Tokenizer     ManifestTokenizerArtifact
	Weights       ManifestWeightsArtifact
	DTypes        []ManifestDTypeEntry
	Operations    []ManifestOperation
	Parity        ManifestParity
	Fixtures      []ManifestFixture
}

// Clone mengembalikan salinan manifest yang tidak berbagi slice.
func (m *ModelCompatibilityManifest) Clone() *ModelCompatibilityManifest {
	if m == nil {
		return nil
	}
	result := *m
	result.Tokenizer.Assets = append([]string(nil), m.Tokenizer.Assets...)
	result.DTypes = append([]ManifestDTypeEntry(nil), m.DTypes...)
	result.Operations = append([]ManifestOperation(nil), m.Operations...)
	result.Fixtures = append([]ManifestFixture(nil), m.Fixtures...)
	return &result
}

// OperationNames mengembalikan nama operator unik secara terurut.
func (m *ModelCompatibilityManifest) OperationNames() []string {
	if m == nil {
		return nil
	}
	seen := make(map[string]struct{}, len(m.Operations))
	names := make([]string, 0, len(m.Operations))
	for _, op := range m.Operations {
		if _, ok := seen[op.Name]; ok {
			continue
		}
		seen[op.Name] = struct{}{}
		names = append(names, op.Name)
	}
	sort.Strings(names)
	return names
}

// FixturePaths mengembalikan path fixture secara terurut.
func (m *ModelCompatibilityManifest) FixturePaths() []string {
	if m == nil {
		return nil
	}
	paths := make([]string, 0, len(m.Fixtures))
	for _, fixture := range m.Fixtures {
		paths = append(paths, fixture.Path)
	}
	sort.Strings(paths)
	return paths
}
