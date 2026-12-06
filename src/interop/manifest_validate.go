package interop

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

func statusRank(status SupportStatus) int {
	switch status {
	case StatusUnsupported:
		return 0
	case StatusPlanned:
		return 1
	case StatusExperimental:
		return 2
	case StatusSupported:
		return 3
	default:
		return -1
	}
}

// Validate memeriksa konsistensi manifest terhadap registri global.
func (m *ModelCompatibilityManifest) Validate() error {
	if m == nil {
		return fmt.Errorf("%w: nil compatibility manifest", errs.ErrInvalidArgument)
	}
	if m.Version != ManifestVersion {
		return fmt.Errorf("%w: manifest version %d, want %d", errs.ErrUnsupportedSerializationVersion, m.Version, ManifestVersion)
	}
	if m.MatrixVersion != CompatibilityMatrixVersion {
		return fmt.Errorf("%w: matrix version %d, want %d", errs.ErrUnsupportedSerializationVersion, m.MatrixVersion, CompatibilityMatrixVersion)
	}
	arch, ok := LookupHuggingFaceArchitecture(m.Architecture)
	if !ok {
		return fmt.Errorf("%w: unknown manifest architecture %q", errs.ErrUnsupportedOperation, m.Architecture)
	}
	if err := m.Status.Validate(); err != nil {
		return fmt.Errorf("manifest status: %w", err)
	}
	rank := statusRank(m.Status)
	if rank > statusRank(arch.Status) {
		return fmt.Errorf("%w: manifest status %s exceeds architecture status %s", errs.ErrInvalidArgument, m.Status, arch.Status)
	}
	anyParity := false
	allParity := true
	for _, dimension := range manifestDimensions {
		has := m.Parity.Has(dimension)
		anyParity = anyParity || has
		allParity = allParity && has
	}
	if m.Status == StatusSupported && !allParity {
		return fmt.Errorf("%w: supported manifest requires all parity dimensions", errs.ErrInvalidState)
	}
	if m.Status == StatusPlanned && anyParity {
		return fmt.Errorf("%w: planned manifest cannot claim parity", errs.ErrInvalidState)
	}
	if err := m.Config.Validate(); err != nil {
		return fmt.Errorf("manifest config: %w", err)
	}
	if err := m.Tokenizer.Validate(); err != nil {
		return fmt.Errorf("manifest tokenizer: %w", err)
	}
	if err := m.Weights.Validate(); err != nil {
		return fmt.Errorf("manifest weights: %w", err)
	}
	if err := validateManifestDTypes(m.DTypes, rank); err != nil {
		return fmt.Errorf("manifest dtypes: %w", err)
	}
	if err := validateManifestOperations(m.Operations, m.DTypes, rank); err != nil {
		return fmt.Errorf("manifest operations: %w", err)
	}
	return validateManifestFixtures(m.Fixtures)
}

func (a ManifestConfigArtifact) Validate() error {
	if a.Format != FormatHuggingFace {
		return fmt.Errorf("%w: manifest config format %q", errs.ErrUnsupportedOperation, a.Format)
	}
	if a.Version != HuggingFaceMetadataVersion {
		return fmt.Errorf("%w: manifest config version %d, want %d", errs.ErrUnsupportedSerializationVersion, a.Version, HuggingFaceMetadataVersion)
	}
	return nil
}

func (a ManifestTokenizerArtifact) Validate() error {
	if a.Format != FormatHuggingFace {
		return fmt.Errorf("%w: manifest tokenizer format %q", errs.ErrUnsupportedOperation, a.Format)
	}
	if len(a.Assets) == 0 {
		return fmt.Errorf("%w: manifest tokenizer assets are required", errs.ErrInvalidArgument)
	}
	hasVocab := false
	for i, asset := range a.Assets {
		if i > 0 && a.Assets[i-1] >= asset {
			return fmt.Errorf("%w: manifest tokenizer assets must be sorted and unique", errs.ErrInvalidArgument)
		}
		if !knownTokenizerAsset(asset) {
			return fmt.Errorf("%w: unknown tokenizer asset %q", errs.ErrUnsupportedOperation, asset)
		}
		if asset == "vocab.json" || asset == "vocab.txt" {
			hasVocab = true
		}
	}
	if !hasVocab {
		return fmt.Errorf("%w: manifest tokenizer requires a vocabulary asset", errs.ErrInvalidArgument)
	}
	if a.VocabularyDigest != "" {
		if err := ValidateVocabularyDigest(a.VocabularyDigest); err != nil {
			return err
		}
	}
	return nil
}

// ValidateVocabularyDigest memeriksa bentuk digest kosakata:
// "sha256:" diikuti tepat 64 karakter hex lowercase.
func ValidateVocabularyDigest(digest string) error {
	const prefix = "sha256:"
	if !strings.HasPrefix(digest, prefix) || len(digest) != len(prefix)+64 {
		return fmt.Errorf("%w: vocabulary digest %q must be sha256:<64 hex>", errs.ErrInvalidArgument, digest)
	}
	for _, c := range digest[len(prefix):] {
		if !(c >= '0' && c <= '9' || c >= 'a' && c <= 'f') {
			return fmt.Errorf("%w: vocabulary digest %q must be lowercase hex", errs.ErrInvalidArgument, digest)
		}
	}
	return nil
}

func (a ManifestWeightsArtifact) Validate() error {
	if err := a.Format.Validate(); err != nil {
		return err
	}
	if err := a.Layout.Validate(); err != nil {
		return err
	}
	if a.Layout == ManifestLayoutSharded {
		if a.Format != FormatSafetensors {
			return fmt.Errorf("%w: sharded manifest weights require safetensors, got %q", errs.ErrUnsupportedOperation, a.Format)
		}
		if a.IndexVersion != SafetensorsIndexVersion {
			return fmt.Errorf("%w: manifest index version %d, want %d", errs.ErrUnsupportedSerializationVersion, a.IndexVersion, SafetensorsIndexVersion)
		}
		return nil
	}
	if a.IndexVersion != 0 {
		return fmt.Errorf("%w: single-file manifest weights cannot declare an index version", errs.ErrInvalidArgument)
	}
	return nil
}

func validateManifestDTypes(entries []ManifestDTypeEntry, rank int) error {
	if len(entries) == 0 {
		return fmt.Errorf("%w: manifest dtypes are required", errs.ErrInvalidArgument)
	}
	seen := make(map[[2]string]struct{}, len(entries))
	for i, entry := range entries {
		if i > 0 && manifestDTypesLess(entry, entries[i-1]) {
			return fmt.Errorf("%w: manifest dtypes must be sorted", errs.ErrInvalidArgument)
		}
		key := [2]string{string(entry.Format), entry.Name}
		if _, ok := seen[key]; ok {
			return fmt.Errorf("%w: duplicate manifest dtype %s/%s", errs.ErrInvalidArgument, entry.Format, entry.Name)
		}
		seen[key] = struct{}{}
		mapping, ok := LookupDType(entry.Format, entry.Name)
		if !ok {
			return fmt.Errorf("%w: %s dtype %q", errs.ErrUnsupportedDType, entry.Format, entry.Name)
		}
		if mapping.Status == StatusUnsupported || statusRank(mapping.Status) < rank {
			return fmt.Errorf("%w: %s dtype %q has status %s", errs.ErrUnsupportedDType, entry.Format, entry.Name, mapping.Status)
		}
	}
	return nil
}

func manifestDTypesLess(a, b ManifestDTypeEntry) bool {
	if a.Format != b.Format {
		return a.Format < b.Format
	}
	return a.Name < b.Name
}

func validateManifestOperations(entries []ManifestOperation, dtypes []ManifestDTypeEntry, rank int) error {
	if len(entries) == 0 {
		return fmt.Errorf("%w: manifest operations are required", errs.ErrInvalidArgument)
	}
	available := make(map[dtype.DType]struct{})
	for _, entry := range dtypes {
		if entry.Format == FormatONNX {
			mapping, _ := LookupDType(entry.Format, entry.Name)
			available[mapping.DType] = struct{}{}
		}
	}
	seen := make(map[[2]string]struct{}, len(entries))
	for i, entry := range entries {
		if i > 0 && (entry.Name < entries[i-1].Name || entry.Name == entries[i-1].Name && entry.Opset < entries[i-1].Opset) {
			return fmt.Errorf("%w: manifest operations must be sorted", errs.ErrInvalidArgument)
		}
		key := [2]string{entry.Name, fmt.Sprintf("%d", entry.Opset)}
		if _, ok := seen[key]; ok {
			return fmt.Errorf("%w: duplicate manifest operation %q at opset %d", errs.ErrInvalidArgument, entry.Name, entry.Opset)
		}
		seen[key] = struct{}{}
		mapping, ok := LookupOperator(entry.Name, entry.Opset)
		if !ok || mapping.Status == StatusUnsupported || statusRank(mapping.Status) < rank {
			return fmt.Errorf("%w: ONNX operator %q at opset %d", errs.ErrUnsupportedOperation, entry.Name, entry.Opset)
		}
		found := false
		for _, value := range mapping.DTypes {
			if _, ok := available[value]; ok {
				found = true
				break
			}
		}
		if !found {
			return fmt.Errorf("%w: manifest lacks an ONNX dtype for operator %q", errs.ErrUnsupportedDType, entry.Name)
		}
	}
	return nil
}

func validateManifestFixtures(entries []ManifestFixture) error {
	seen := make(map[[2]string]struct{}, len(entries))
	for i, fixture := range entries {
		if err := fixture.Dimension.Validate(); err != nil {
			return err
		}
		if err := validateManifestFixturePath(fixture.Path); err != nil {
			return err
		}
		raw, err := hex.DecodeString(fixture.Digest)
		if err != nil || len(raw) != sha256.Size || fixture.Digest != hex.EncodeToString(raw) {
			return fmt.Errorf("%w: manifest fixture %q has an invalid SHA-256 digest", errs.ErrInvalidSerialization, fixture.Path)
		}
		if i > 0 && (fixture.Dimension < entries[i-1].Dimension || fixture.Dimension == entries[i-1].Dimension && fixture.Path < entries[i-1].Path) {
			return fmt.Errorf("%w: manifest fixtures must be sorted", errs.ErrInvalidArgument)
		}
		key := [2]string{string(fixture.Dimension), fixture.Path}
		if _, ok := seen[key]; ok {
			return fmt.Errorf("%w: duplicate manifest fixture %s/%s", errs.ErrInvalidArgument, fixture.Dimension, fixture.Path)
		}
		seen[key] = struct{}{}
	}
	return nil
}

func knownTokenizerAsset(name string) bool {
	switch name {
	case "vocab.json", "vocab.txt", "merges.txt", "added_tokens.json", "special_tokens_map.json", "tokenizer_config.json":
		return true
	default:
		return false
	}
}
