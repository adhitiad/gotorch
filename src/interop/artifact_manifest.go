package interop

import (
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// ArtifactFileRole mengklasifikasikan satu berkas anggota artefak.
// Peran adalah deklarasi produser yang divalidasi terhadap daftar
// tertutup; peran tidak pernah dipakai untuk menebak format berkas.
type ArtifactFileRole string

const (
	ArtifactFileRoleWeights      ArtifactFileRole = "weights"
	ArtifactFileRoleConfig       ArtifactFileRole = "config"
	ArtifactFileRoleTokenizer    ArtifactFileRole = "tokenizer"
	ArtifactFileRoleGraph        ArtifactFileRole = "graph"
	ArtifactFileRoleGeneration   ArtifactFileRole = "generation"
	ArtifactFileRoleAdapter      ArtifactFileRole = "adapter"
	ArtifactFileRoleExternalData ArtifactFileRole = "external-data"
	ArtifactFileRoleLicense      ArtifactFileRole = "license"
	ArtifactFileRoleMetadata     ArtifactFileRole = "metadata"
)

// Validate memeriksa apakah peran berkas dikenal.
func (r ArtifactFileRole) Validate() error {
	switch r {
	case ArtifactFileRoleWeights, ArtifactFileRoleConfig, ArtifactFileRoleTokenizer,
		ArtifactFileRoleGraph, ArtifactFileRoleGeneration, ArtifactFileRoleAdapter,
		ArtifactFileRoleExternalData, ArtifactFileRoleLicense, ArtifactFileRoleMetadata:
		return nil
	default:
		return fmt.Errorf("%w: unknown artifact file role %q", errs.ErrInvalidArgument, string(r))
	}
}

// ArtifactFile mendeskripsikan satu berkas anggota artefak: basename
// polos (tanpa separator atau traversal), ukuran, dan digest opsional.
type ArtifactFile struct {
	Name      string           `json:"name"`
	Role      ArtifactFileRole `json:"role"`
	SizeBytes int64            `json:"size_bytes"`
	SHA256    string           `json:"sha256,omitempty"`
}

// Validate memeriksa satu entri berkas terhadap batas kontrak.
func (f ArtifactFile) Validate(limits ArtifactContractLimits) error {
	if err := validateArtifactContractString(f.Name, limits.MaxStringBytes, "artifact file name", false); err != nil {
		return err
	}
	if err := validateShardFileName(f.Name); err != nil {
		return err
	}
	if err := f.Role.Validate(); err != nil {
		return err
	}
	if f.SizeBytes < 0 {
		return fmt.Errorf("%w: artifact file %q size must not be negative", errs.ErrInvalidArgument, f.Name)
	}
	return validateArtifactDigestField(f.SHA256, "artifact file sha256")
}

// berkas anggota beserta ukuran/digest, serta rujukan arsitektur,
// tokenizer, kuantisasi, lisensi, dan provenance. Manifest ini adalah
// deskripsi struktural, bukan entri registry TASK_19 dan bukan bukti
// bahwa artefak dapat dirakit atau dieksekusi.
type ArtifactManifest struct {
	SchemaVersion uint32                   `json:"schema_version"`
	ArtifactID    string                   `json:"artifact_id"`
	Kind          ArtifactKind             `json:"kind"`
	Format        ArtifactFormatID         `json:"format"`
	FormatVersion string                   `json:"format_version"`
	Producer      string                   `json:"producer,omitempty"`
	Revision      string                   `json:"revision,omitempty"`
	Files         []ArtifactFile           `json:"files"`
	Architecture  *ArtifactArchitectureRef `json:"architecture,omitempty"`
	Tokenizer     *ArtifactTokenizerRef    `json:"tokenizer,omitempty"`
	Quantization  *ArtifactQuantization    `json:"quantization,omitempty"`
	License       string                   `json:"license,omitempty"`
	Provenance    ArtifactProvenance       `json:"provenance,omitempty"`
}

// Validate memeriksa manifest terhadap batas kontrak dan semantik wajib:
// versi skema yang didukung, pasangan jenis/format yang sah, berkas
// terurut unik dengan total yang tidak overflow, dan rujukan silang.
func (m ArtifactManifest) Validate(limits ArtifactContractLimits) error {
	if err := limits.Validate(); err != nil {
		return err
	}
	if err := m.Kind.Validate(); err != nil {
		return err
	}
	switch m.Kind {
	case ArtifactKindStorage, ArtifactKindGraph:
	default:
		return fmt.Errorf("%w: artifact kind %q is a classification or nested descriptor, not an inspectable single-artifact manifest", errs.ErrUnsupportedOperation, m.Kind)
	}
	filesByName, err := validateArtifactCore(m.SchemaVersion, m.ArtifactID, m.Format, m.FormatVersion, m.Files, limits)
	if err != nil {
		return err
	}
	kind, _ := m.Format.Kind()
	if kind != m.Kind {
		return fmt.Errorf("%w: artifact kind %q does not match format %q kind %q", errs.ErrInvalidArgument, m.Kind, m.Format, kind)
	}
	if m.Producer != "" {
		if err := validateArtifactContractString(m.Producer, limits.MaxStringBytes, "artifact producer", false); err != nil {
			return err
		}
		if strings.TrimSpace(m.Producer) != m.Producer {
			return fmt.Errorf("%w: artifact producer has surrounding whitespace", errs.ErrInvalidArgument)
		}
	}
	if m.Revision != "" {
		if err := validateArtifactIdentifier(m.Revision, limits.MaxStringBytes, "artifact revision"); err != nil {
			return err
		}
	}
	requiredRole := ArtifactFileRoleWeights
	if m.Kind == ArtifactKindGraph {
		requiredRole = ArtifactFileRoleGraph
	}
	hasRequired := false
	for _, f := range m.Files {
		if f.Role == requiredRole {
			hasRequired = true
		}
	}
	if !hasRequired {
		return fmt.Errorf("%w: artifact manifest requires at least one %q file", errs.ErrInvalidArgument, requiredRole)
	}
	if m.Architecture != nil {
		if err := m.Architecture.Validate(limits); err != nil {
			return err
		}
	}
	if m.Tokenizer != nil {
		if err := m.Tokenizer.Validate(limits); err != nil {
			return err
		}
		for _, name := range m.Tokenizer.Files {
			if _, ok := filesByName[name]; !ok {
				return fmt.Errorf("%w: artifact tokenizer file %q is not declared in files", errs.ErrInvalidArgument, name)
			}
		}
	}
	if m.Quantization != nil {
		if err := m.Quantization.Validate(limits); err != nil {
			return err
		}
	}
	if m.License != "" {
		if err := validateArtifactContractString(m.License, limits.MaxStringBytes, "artifact license", false); err != nil {
			return err
		}
		if strings.TrimSpace(m.License) != m.License {
			return fmt.Errorf("%w: artifact license has surrounding whitespace", errs.ErrInvalidArgument)
		}
	}
	return m.Provenance.Validate(limits)
}

// validateArtifactCore memeriksa medan identitas bersama kedua manifest:
// versi skema, ID, format+versi format, dan daftar berkas kanonik. Ia
// mengembalikan peta nama→berkas untuk pemeriksaan rujukan silang.
func validateArtifactCore(schemaVersion uint32, artifactID string, format ArtifactFormatID, formatVersion string, files []ArtifactFile, limits ArtifactContractLimits) (map[string]ArtifactFile, error) {
	if schemaVersion == 0 {
		return nil, fmt.Errorf("%w: artifact manifest schema_version is required", errs.ErrInvalidArgument)
	}
	if schemaVersion != ArtifactSchemaVersion {
		return nil, fmt.Errorf("%w: artifact manifest schema_version %d is not supported, want %d", errs.ErrUnsupportedSerializationVersion, schemaVersion, ArtifactSchemaVersion)
	}
	if err := validateArtifactIdentifier(artifactID, limits.MaxStringBytes, "artifact_id"); err != nil {
		return nil, err
	}
	if err := format.Validate(); err != nil {
		return nil, err
	}
	if _, err := parseArtifactFormatVersion(format, formatVersion); err != nil {
		return nil, err
	}
	if len(files) == 0 {
		return nil, fmt.Errorf("%w: artifact manifest requires at least one file", errs.ErrInvalidArgument)
	}
	if len(files) > limits.MaxFiles {
		return nil, &ResourceLimitError{Limit: "artifact_files", Actual: int64(len(files)), Allowed: int64(limits.MaxFiles)}
	}
	byName := make(map[string]ArtifactFile, len(files))
	var total int64
	for i, f := range files {
		if err := f.Validate(limits); err != nil {
			return nil, err
		}
		if i > 0 && files[i-1].Name >= f.Name {
			return nil, fmt.Errorf("%w: artifact files must be sorted by unique name", errs.ErrInvalidArgument)
		}
		byName[f.Name] = f
		next, err := checkedArtifactAdd(total, f.SizeBytes)
		if err != nil {
			return nil, err
		}
		total = next
		if total > limits.MaxTotalBytes {
			return nil, &ResourceLimitError{Limit: "artifact_total_bytes", Actual: total, Allowed: limits.MaxTotalBytes}
		}
	}
	return byName, nil
}

func parseArtifactFormatVersion(format ArtifactFormatID, value string) (int64, error) {
	versionRange, ok := ArtifactFormatVersionRange(format)
	if !ok {
		return 0, fmt.Errorf("%w: unknown artifact format %q", errs.ErrInvalidArgument, string(format))
	}
	parsed, err := strconv.ParseInt(value, 10, 64)
	if err != nil || strconv.FormatInt(parsed, 10) != value {
		return 0, fmt.Errorf("%w: artifact format_version %q is not a canonical integer", errs.ErrInvalidArgument, value)
	}
	if !versionRange.Contains(parsed) {
		return 0, fmt.Errorf("%w: artifact format %s version %d is not supported, want %d..%d", errs.ErrUnsupportedSerializationVersion, format, parsed, versionRange.Min, versionRange.Max)
	}
	return parsed, nil
}

// Clone mengembalikan salinan bebas alias dari manifest.
func (m ArtifactManifest) Clone() ArtifactManifest {
	result := m
	result.Files = append([]ArtifactFile(nil), m.Files...)
	if m.Architecture != nil {
		copyValue := *m.Architecture
		result.Architecture = &copyValue
	}
	if m.Tokenizer != nil {
		copyValue := *m.Tokenizer
		copyValue.Files = append([]string(nil), m.Tokenizer.Files...)
		result.Tokenizer = &copyValue
	}
	if m.Quantization != nil {
		copyValue := *m.Quantization
		result.Quantization = &copyValue
	}
	return result
}

// Canonicalize mengembalikan salinan dengan semua daftar terurut secara
// kanonik dan tervalidasi terhadap batas yang diberikan.
func (m ArtifactManifest) Canonicalize(limits ArtifactContractLimits) (ArtifactManifest, error) {
	result := m.Clone()
	sort.Slice(result.Files, func(i, j int) bool { return result.Files[i].Name < result.Files[j].Name })
	if result.Tokenizer != nil {
		sort.Strings(result.Tokenizer.Files)
	}
	if err := result.Validate(limits); err != nil {
		return ArtifactManifest{}, err
	}
	return result, nil
}

// MarshalArtifactManifest memvalidasi bentuk kanonik manifest dan
// menghasilkan JSON deterministik: manifest yang sama selalu menghasilkan
// byte yang sama.
func MarshalArtifactManifest(m ArtifactManifest, limits ArtifactContractLimits) ([]byte, error) {
	canonical, err := m.Canonicalize(limits)
	if err != nil {
		return nil, err
	}
	data, err := json.Marshal(canonical)
	if err != nil {
		return nil, fmt.Errorf("marshal artifact manifest: %w", err)
	}
	return data, nil
}

// ParseArtifactManifest mengurai JSON manifest secara ketat (field asing
// dan kunci duplikat ditolak) lalu memvalidasi semantik wajibnya.
func ParseArtifactManifest(data []byte, limits ArtifactContractLimits) (*ArtifactManifest, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	var manifest ArtifactManifest
	if err := decodeArtifactJSONStrict(data, limits, &manifest); err != nil {
		return nil, err
	}
	if err := manifest.Validate(limits); err != nil {
		return nil, err
	}
	return &manifest, nil
}
