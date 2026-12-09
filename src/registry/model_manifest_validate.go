package registry

import (
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

func (s ManifestStatus) Validate() error {
	switch s {
	case ManifestStatusSupported, ManifestStatusExperimental, ManifestStatusUnsupported, ManifestStatusDeprecated:
		return nil
	default:
		return fmt.Errorf("%w: unknown manifest status %q", errs.ErrInvalidArgument, s)
	}
}

func (m ModelIdentity) Validate() error {
	if err := validateName(m.Name); err != nil {
		return err
	}
	if m.Family != "" {
		if err := validateSlug(m.Family, MaxNameBytes, "model family"); err != nil {
			return err
		}
	}
	return nil
}

func (f ManifestTensorFile) Validate() error {
	if err := validateSlug(f.Name, MaxNameBytes, "tensor file name"); err != nil {
		return err
	}
	if err := validateRelativePath(f.Path, MaxPathBytes, "tensor file path"); err != nil {
		return err
	}
	if err := validateManifestDigest(f.Digest); err != nil {
		return err
	}
	if f.Size < 0 {
		return fmt.Errorf("%w: tensor file size must not be negative", errs.ErrInvalidArgument)
	}
	if err := validateSlug(f.Format, MaxFormatBytes, "tensor file format"); err != nil {
		return err
	}
	if f.Role != "" {
		if err := validateSlug(f.Role, MaxFormatBytes, "tensor file role"); err != nil {
			return err
		}
	}
	return nil
}

func (a ManifestArchitecture) Validate() error {
	if err := validateSlug(a.Name, MaxNameBytes, "architecture"); err != nil {
		return err
	}
	if a.Variant != "" {
		if err := validateSlug(a.Variant, MaxNameBytes, "architecture variant"); err != nil {
			return err
		}
	}
	return nil
}

func (t ManifestTokenizer) Validate() error {
	if t.Type == "" && !t.Required && t.Config == "" && len(t.Files) == 0 && t.Digest == "" &&
		t.VocabularyDigest == "" && t.VocabularySize == 0 && len(t.SpecialTokens) == 0 {
		return nil
	}
	if err := validateSlug(t.Type, MaxNameBytes, "tokenizer type"); err != nil {
		return err
	}
	if t.Config != "" {
		if err := validateRelativePath(t.Config, MaxPathBytes, "tokenizer config"); err != nil {
			return err
		}
	}
	if len(t.Files) > MaxArtifacts {
		return fmt.Errorf("%w: tokenizer file limit %d exceeded", errs.ErrInvalidArgument, MaxArtifacts)
	}
	seen := map[string]struct{}{}
	for _, f := range t.Files {
		if err := validateRelativePath(f, MaxPathBytes, "tokenizer file"); err != nil {
			return err
		}
		if _, ok := seen[f]; ok {
			return fmt.Errorf("%w: duplicate tokenizer file %q", errs.ErrInvalidArgument, f)
		}
		seen[f] = struct{}{}
	}
	if t.Digest != "" {
		if err := validateManifestDigest(t.Digest); err != nil {
			return err
		}
	}
	if t.VocabularyDigest != "" {
		if err := validateManifestDigest(t.VocabularyDigest); err != nil {
			return fmt.Errorf("vocabulary digest: %w", err)
		}
	}
	if t.VocabularySize < 0 {
		return fmt.Errorf("%w: tokenizer vocabulary size must not be negative", errs.ErrInvalidArgument)
	}
	if len(t.SpecialTokens) > MaxSpecialTokens {
		return fmt.Errorf("%w: special token limit %d exceeded", errs.ErrResourceExhausted, MaxSpecialTokens)
	}
	seenIDs := make(map[int64]struct{}, len(t.SpecialTokens))
	for name, id := range t.SpecialTokens {
		if len(name) == 0 || len(name) > MaxNameBytes {
			return fmt.Errorf("%w: special token name must be between 1 and %d bytes", errs.ErrInvalidArgument, MaxNameBytes)
		}
		for i := 0; i < len(name); i++ {
			if name[i] < 0x20 || name[i] == 0x7f {
				return fmt.Errorf("%w: special token name contains control characters", errs.ErrInvalidArgument)
			}
		}
		if id < 0 {
			return fmt.Errorf("%w: special token %q id must not be negative", errs.ErrInvalidArgument, name)
		}
		if t.VocabularySize > 0 && id >= t.VocabularySize {
			return fmt.Errorf("%w: special token %q id %d is outside vocabulary size %d", errs.ErrInvalidArgument, name, id, t.VocabularySize)
		}
		if _, ok := seenIDs[id]; ok {
			return fmt.Errorf("%w: duplicate special token id %d", errs.ErrInvalidArgument, id)
		}
		seenIDs[id] = struct{}{}
	}
	return nil
}

func (q ManifestQuantization) Validate() error {
	if err := validateSlug(q.Method, MaxFormatBytes, "quantization method"); err != nil {
		return err
	}
	if q.Bits <= 0 || q.Bits > 32 {
		return fmt.Errorf("%w: quantization bits must be in [1,32]", errs.ErrInvalidArgument)
	}
	if q.Group < 0 {
		return fmt.Errorf("%w: quantization group size must not be negative", errs.ErrInvalidArgument)
	}
	if q.Weight != "" {
		if err := validateSlug(q.Weight, MaxFormatBytes, "quantization weight dtype"); err != nil {
			return err
		}
	}
	if q.Compute != "" {
		if err := validateSlug(q.Compute, MaxFormatBytes, "quantization compute dtype"); err != nil {
			return err
		}
	}
	return nil
}

func (a ManifestAdapterDependency) Validate() error {
	if err := validateSlug(a.Name, MaxNameBytes, "adapter name"); err != nil {
		return err
	}
	if err := validateSlug(a.Type, MaxFormatBytes, "adapter type"); err != nil {
		return err
	}
	if a.Revision != "" {
		if err := validateSlug(a.Revision, MaxRevisionBytes, "adapter revision"); err != nil {
			return err
		}
	}
	if a.Digest != "" {
		if err := validateManifestDigest(a.Digest); err != nil {
			return err
		}
	}
	return nil
}

func (c ManifestContextLimits) Validate() error {
	for _, pair := range []struct {
		name string
		v    int
	}{
		{"max_context_tokens", c.MaxContextTokens},
		{"max_batch_tokens", c.MaxBatchTokens},
		{"max_batch_size", c.MaxBatchSize},
	} {
		if pair.v < 0 {
			return fmt.Errorf("%w: %s must not be negative", errs.ErrInvalidArgument, pair.name)
		}
	}
	return nil
}

func (r ManifestRuntimeRequirements) Validate() error {
	if r.MinRuntimeVersion != "" {
		if err := validateVersion(r.MinRuntimeVersion); err != nil {
			return fmt.Errorf("runtime minimum version: %w", err)
		}
	}
	if err := validateSlugList(r.RequiredOps, MaxOperators, MaxNameBytes, "required op"); err != nil {
		return err
	}
	if err := validateSlugList(r.RequiredFeatures, MaxRuntimeReqs, MaxNameBytes, "required feature"); err != nil {
		return err
	}
	return nil
}

func (s ManifestSource) Validate() error {
	if err := validateOptionalText(s.Publisher, MaxPublisherBytes, "publisher"); err != nil {
		return err
	}
	if s.URL != "" {
		if len(s.URL) > MaxSourceURLBytes || strings.ContainsAny(s.URL, " \t\r\n\x00") {
			return fmt.Errorf("%w: source url is invalid", errs.ErrInvalidArgument)
		}
		lower := strings.ToLower(s.URL)
		if !strings.HasPrefix(lower, "https://") && !strings.HasPrefix(lower, "http://") && !strings.HasPrefix(lower, "file://") {
			return fmt.Errorf("%w: source url must have an explicit scheme", errs.ErrInvalidArgument)
		}
	}
	if s.Commit != "" {
		if err := validateSlug(s.Commit, MaxRevisionBytes, "source commit"); err != nil {
			return err
		}
	}
	return nil
}

func (p ManifestProvenance) Validate() error {
	if err := validateOptionalText(p.CreatedAt, MaxContextBytes, "provenance created_at"); err != nil {
		return err
	}
	if err := validateOptionalText(p.Builder, MaxPublisherBytes, "provenance builder"); err != nil {
		return err
	}
	if p.SourceDigest != "" {
		if err := validateManifestDigest(p.SourceDigest); err != nil {
			return err
		}
	}
	if err := validateOptionalText(p.Signature, 4096, "provenance signature"); err != nil {
		return err
	}
	if err := validateNoSecretMaterial(p.Signature, "provenance signature"); err != nil {
		return err
	}
	if p.SignatureKeyID != "" {
		if err := validateSlug(p.SignatureKeyID, MaxNameBytes, "signature key id"); err != nil {
			return err
		}
	}
	if err := validateOptionalText(p.VerificationNote, MaxDescriptionBytes, "verification note"); err != nil {
		return err
	}
	return nil
}

func (m *ModelManifest) Validate() error {
	if m == nil {
		return fmt.Errorf("%w: nil model manifest", errs.ErrInvalidArgument)
	}
	switch m.SchemaVersion {
	case ModelManifestSchemaVersionV1, ModelManifestSchemaVersion:
	default:
		return fmt.Errorf("%w: model manifest schema version %d is unsupported", errs.ErrUnsupportedSerializationVersion, m.SchemaVersion)
	}
	if m.SchemaVersion == ModelManifestSchemaVersionV1 && m.hasInterchangeFields() {
		return fmt.Errorf("%w: interchange fields require model manifest schema version %d", errs.ErrUnsupportedSerializationVersion, ModelManifestSchemaVersion)
	}
	if err := m.Model.Validate(); err != nil {
		return err
	}
	if err := validateSlug(m.Revision, MaxRevisionBytes, "revision"); err != nil {
		return err
	}
	if len(m.Artifacts) == 0 || len(m.Artifacts) > MaxTensorFiles {
		return fmt.Errorf("%w: artifacts must contain 1..%d entries", errs.ErrInvalidArgument, MaxTensorFiles)
	}
	seenArtifact := map[string]struct{}{}
	for _, a := range m.Artifacts {
		if err := a.Validate(); err != nil {
			return err
		}
		if _, ok := seenArtifact[a.Name]; ok {
			return fmt.Errorf("%w: duplicate artifact name %q", errs.ErrInvalidArgument, a.Name)
		}
		seenArtifact[a.Name] = struct{}{}
	}
	if err := m.Architecture.Validate(); err != nil {
		return err
	}
	if err := m.Tokenizer.Validate(); err != nil {
		return err
	}
	if err := validateSlugList(m.DTypes, MaxDTypes, MaxFormatBytes, "dtype"); err != nil {
		return err
	}
	if len(m.Quantization) > MaxQuantizations {
		return fmt.Errorf("%w: quantization limit %d exceeded", errs.ErrInvalidArgument, MaxQuantizations)
	}
	for _, q := range m.Quantization {
		if err := q.Validate(); err != nil {
			return err
		}
	}
	if len(m.AdapterDependencies) > MaxAdapterDeps {
		return fmt.Errorf("%w: adapter dependency limit %d exceeded", errs.ErrInvalidArgument, MaxAdapterDeps)
	}
	seenAdapter := map[string]struct{}{}
	for _, dep := range m.AdapterDependencies {
		if err := dep.Validate(); err != nil {
			return err
		}
		if _, ok := seenAdapter[dep.Name]; ok {
			return fmt.Errorf("%w: duplicate adapter dependency %q", errs.ErrInvalidArgument, dep.Name)
		}
		seenAdapter[dep.Name] = struct{}{}
	}
	if err := m.Context.Validate(); err != nil {
		return err
	}
	if err := m.Runtime.Validate(); err != nil {
		return err
	}
	if err := validateOptionalText(m.License, MaxLicenseIDBytes, "license"); err != nil {
		return err
	}
	if err := m.Source.Validate(); err != nil {
		return err
	}
	if err := m.Provenance.Validate(); err != nil {
		return err
	}
	if err := m.Status.Validate(); err != nil {
		return err
	}
	if err := m.validateInterchangeFields(); err != nil {
		return err
	}
	// Manifest yang unsupported tetap valid secara struktural; resolver yang
	// memutuskan apakah bisa dieksekusi. Status supported/experimental tidak
	// boleh tanpa deklarasi format artefak yang konkret.
	for _, a := range m.Artifacts {
		if a.Format == "" {
			return fmt.Errorf("%w: artifact format is required", errs.ErrInvalidArgument)
		}
	}
	return nil
}

func validateManifestDigest(digest string) error {
	const prefix = "sha256:"
	if !strings.HasPrefix(digest, prefix) || len(digest) != len(prefix)+64 {
		return fmt.Errorf("%w: digest must be sha256:<64 lowercase hex>", errs.ErrInvalidArgument)
	}
	return validateDigest(strings.TrimPrefix(digest, prefix))
}

func validateSlugList(values []string, maxItems, maxBytes int, label string) error {
	if len(values) > maxItems {
		return fmt.Errorf("%w: %s limit %d exceeded", errs.ErrInvalidArgument, label, maxItems)
	}
	seen := make(map[string]struct{}, len(values))
	for _, v := range values {
		if err := validateSlug(v, maxBytes, label); err != nil {
			return err
		}
		if _, ok := seen[v]; ok {
			return fmt.Errorf("%w: duplicate %s %q", errs.ErrInvalidArgument, label, v)
		}
		seen[v] = struct{}{}
	}
	return nil
}
