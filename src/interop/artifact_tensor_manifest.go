package interop

import (
	"encoding/json"
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// CanonicalAdapterRef menunjuk adapter tambahan (mis. LoRA) yang menjadi
// bagian dari satu model. Rank adalah peringkat yang dinyatakan produser;
// nol berarti tidak dinyatakan oleh referensi kanonik ini.
type CanonicalAdapterRef struct {
	Name string `json:"name"`
	File string `json:"file"`
	Kind string `json:"kind"`
	Rank int64  `json:"rank,omitempty"`
}

func (a CanonicalAdapterRef) validate(limits ArtifactContractLimits, filesByName map[string]ArtifactFile) error {
	if err := validateArtifactIdentifier(a.Name, limits.MaxStringBytes, "canonical adapter name"); err != nil {
		return err
	}
	if err := validateArtifactContractString(a.File, limits.MaxStringBytes, "canonical adapter file", false); err != nil {
		return err
	}
	if err := validateShardFileName(a.File); err != nil {
		return err
	}
	if _, ok := filesByName[a.File]; !ok {
		return fmt.Errorf("%w: canonical adapter file %q is not declared in files", errs.ErrInvalidArgument, a.File)
	}
	if err := validateArtifactToken(a.Kind, limits.MaxStringBytes, "canonical adapter kind"); err != nil {
		return err
	}
	if a.Rank < 0 {
		return fmt.Errorf("%w: canonical adapter rank must not be negative", errs.ErrInvalidArgument)
	}
	return nil
}

// CanonicalTensorManifest adalah manifest tensor/level-model kanonik:
// rujukan arsitektur/config/tokenizer/generation/adapter/data eksternal
// tanpa asumsi framework di skema inti, daftar berkas untuk validasi
// rentang, dan tensor-tensor dengan rentang byte, encoding, kuantisasi
// bersarang, serta identitas alias tied/shared.
type CanonicalTensorManifest struct {
	SchemaVersion     uint32                   `json:"schema_version"`
	ArtifactID        string                   `json:"artifact_id"`
	Format            ArtifactFormatID         `json:"format"`
	FormatVersion     string                   `json:"format_version"`
	Architecture      *ArtifactArchitectureRef `json:"architecture,omitempty"`
	ConfigFiles       []string                 `json:"config_files,omitempty"`
	Tokenizer         *ArtifactTokenizerRef    `json:"tokenizer,omitempty"`
	GenerationFiles   []string                 `json:"generation_files,omitempty"`
	Adapters          []CanonicalAdapterRef    `json:"adapters,omitempty"`
	ExternalDataFiles []string                 `json:"external_data_files,omitempty"`
	Files             []ArtifactFile           `json:"files"`
	Quantization      *ArtifactQuantization    `json:"quantization,omitempty"`
	Tensors           []CanonicalTensor        `json:"tensors"`
}

// Validate memeriksa manifest tensor kanonik: identitas dan berkas
// bersama, rujukan silang ke berkas yang dinyatakan, nama tensor unik
// terurut, bentuk/byte-range yang tidak overflow dan di dalam berkas,
// serta konsistensi alias dan ketiadaan overlap di luar alias yang sama.
func (m CanonicalTensorManifest) Validate(limits ArtifactContractLimits) error {
	if err := limits.Validate(); err != nil {
		return err
	}
	filesByName, err := validateArtifactCore(m.SchemaVersion, m.ArtifactID, m.Format, m.FormatVersion, m.Files, limits)
	if err != nil {
		return err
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
				return fmt.Errorf("%w: canonical tokenizer file %q is not declared in files", errs.ErrInvalidArgument, name)
			}
		}
	}
	if m.Quantization != nil {
		if err := m.Quantization.Validate(limits); err != nil {
			return err
		}
	}
	for _, group := range []struct {
		field  string
		values []string
	}{
		{"config_files", m.ConfigFiles},
		{"generation_files", m.GenerationFiles},
		{"external_data_files", m.ExternalDataFiles},
	} {
		for _, name := range group.values {
			if err := validateArtifactContractString(name, limits.MaxStringBytes, "canonical manifest "+group.field, false); err != nil {
				return err
			}
			if err := validateShardFileName(name); err != nil {
				return err
			}
			if _, ok := filesByName[name]; !ok {
				return fmt.Errorf("%w: canonical %s entry %q is not declared in files", errs.ErrInvalidArgument, group.field, name)
			}
		}
		if !strictlyAscendingArtifactStrings(group.values) {
			return fmt.Errorf("%w: canonical %s must be sorted and unique", errs.ErrInvalidArgument, group.field)
		}
	}
	previousAdapterKey := ""
	for _, adapter := range m.Adapters {
		if err := adapter.validate(limits, filesByName); err != nil {
			return err
		}
		key := adapter.File + "\x00" + adapter.Name
		if previousAdapterKey != "" && previousAdapterKey >= key {
			return fmt.Errorf("%w: canonical adapters must be sorted by unique file and name", errs.ErrInvalidArgument)
		}
		previousAdapterKey = key
	}
	if len(m.Tensors) > limits.MaxTensors {
		return &ResourceLimitError{Limit: "artifact_tensors", Actual: int64(len(m.Tensors)), Allowed: int64(limits.MaxTensors)}
	}
	aliasSignatures := make(map[string]string)
	for i, tensor := range m.Tensors {
		if err := tensor.validate(limits, filesByName, m.Quantization); err != nil {
			return err
		}
		if i > 0 && m.Tensors[i-1].Name >= tensor.Name {
			return fmt.Errorf("%w: canonical tensors must be sorted by unique name", errs.ErrInvalidArgument)
		}
		if tensor.AliasID != "" {
			signature := canonicalTensorAliasSignature(tensor)
			if existing, ok := aliasSignatures[tensor.AliasID]; ok && existing != signature {
				return fmt.Errorf("%w: canonical tensor alias %q has conflicting storage or shape declarations", errs.ErrInvalidArgument, tensor.AliasID)
			}
			aliasSignatures[tensor.AliasID] = signature
		}
	}
	if err := validateCanonicalTensorOverlaps(m.Tensors); err != nil {
		return err
	}
	// Tensor zip-entry memakai offset virtual terdekompresi, sehingga
	// containment terhadap ukuran berkas fisik tidak berlaku (lihat
	// CanonicalTensor.validate). Penggantinya: total ukuran virtual
	// per berkas wajib berada di dalam budget dekompresi kontrak yang
	// positif; manifest zip-entry tanpa budget dekompresi ditolak.
	zipEntryBytesByFile := make(map[string]int64)
	for _, tensor := range m.Tensors {
		if tensor.StorageEncoding != "zip-entry" {
			continue
		}
		if limits.MaxDecompressedBytes <= 0 {
			return fmt.Errorf("%w: canonical tensor %q uses zip-entry storage without a positive decompressed-byte budget", errs.ErrInvalidArgument, tensor.Name)
		}
		total, err := checkedArtifactAdd(zipEntryBytesByFile[tensor.File], tensor.ByteSize)
		if err != nil {
			return fmt.Errorf("canonical tensor %q: %w", tensor.Name, err)
		}
		zipEntryBytesByFile[tensor.File] = total
		if total > limits.MaxDecompressedBytes {
			return &ResourceLimitError{Limit: "artifact_zip_entry_decompressed_bytes", Actual: total, Allowed: limits.MaxDecompressedBytes}
		}
	}
	return nil
}

func validateCanonicalTensorOverlaps(tensors []CanonicalTensor) error {
	ordered := append([]CanonicalTensor(nil), tensors...)
	sort.Slice(ordered, func(i, j int) bool {
		if ordered[i].File != ordered[j].File {
			return ordered[i].File < ordered[j].File
		}
		if ordered[i].ByteOffset != ordered[j].ByteOffset {
			return ordered[i].ByteOffset < ordered[j].ByteOffset
		}
		return ordered[i].Name < ordered[j].Name
	})
	activeByFile := make(map[string][]CanonicalTensor)
	for _, tensor := range ordered {
		active := activeByFile[tensor.File]
		kept := active[:0]
		for _, other := range active {
			if other.ByteSize == 0 || other.ByteOffset+other.ByteSize <= tensor.ByteOffset {
				continue
			}
			kept = append(kept, other)
			if !canonicalTensorsOverlap(tensor, other) {
				continue
			}
			sameAlias := tensor.AliasID != "" && tensor.AliasID == other.AliasID &&
				canonicalTensorAliasSignature(tensor) == canonicalTensorAliasSignature(other)
			if !sameAlias {
				return fmt.Errorf("%w: canonical tensors %q and %q have overlapping byte ranges in file %q", errs.ErrInvalidSerialization, other.Name, tensor.Name, tensor.File)
			}
		}
		activeByFile[tensor.File] = append(kept, tensor)
	}
	return nil
}

// Clone mengembalikan salinan bebas alias dari manifest tensor.
func (m CanonicalTensorManifest) Clone() CanonicalTensorManifest {
	result := m
	result.ConfigFiles = append([]string(nil), m.ConfigFiles...)
	result.GenerationFiles = append([]string(nil), m.GenerationFiles...)
	result.ExternalDataFiles = append([]string(nil), m.ExternalDataFiles...)
	result.Files = append([]ArtifactFile(nil), m.Files...)
	result.Adapters = append([]CanonicalAdapterRef(nil), m.Adapters...)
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
	result.Tensors = make([]CanonicalTensor, len(m.Tensors))
	for i := range m.Tensors {
		result.Tensors[i] = m.Tensors[i].clone()
	}
	return result
}

// Canonicalize mengembalikan salinan dengan semua daftar terurut secara
// kanonik dan tervalidasi terhadap batas yang diberikan.
func (m CanonicalTensorManifest) Canonicalize(limits ArtifactContractLimits) (CanonicalTensorManifest, error) {
	result := m.Clone()
	sort.Slice(result.Files, func(i, j int) bool { return result.Files[i].Name < result.Files[j].Name })
	sort.Strings(result.ConfigFiles)
	sort.Strings(result.GenerationFiles)
	sort.Strings(result.ExternalDataFiles)
	if result.Tokenizer != nil {
		sort.Strings(result.Tokenizer.Files)
	}
	sort.Slice(result.Adapters, func(i, j int) bool {
		if result.Adapters[i].File != result.Adapters[j].File {
			return result.Adapters[i].File < result.Adapters[j].File
		}
		return result.Adapters[i].Name < result.Adapters[j].Name
	})
	sort.Slice(result.Tensors, func(i, j int) bool { return result.Tensors[i].Name < result.Tensors[j].Name })
	if err := result.Validate(limits); err != nil {
		return CanonicalTensorManifest{}, err
	}
	return result, nil
}

// MarshalCanonicalTensorManifest memvalidasi bentuk kanonik dan
// menghasilkan JSON deterministik.
func MarshalCanonicalTensorManifest(m CanonicalTensorManifest, limits ArtifactContractLimits) ([]byte, error) {
	canonical, err := m.Canonicalize(limits)
	if err != nil {
		return nil, err
	}
	data, err := json.Marshal(canonical)
	if err != nil {
		return nil, fmt.Errorf("marshal canonical tensor manifest: %w", err)
	}
	return data, nil
}

// ParseCanonicalTensorManifest mengurai JSON secara ketat lalu
// memvalidasi semantik manifest tensor kanonik.
func ParseCanonicalTensorManifest(data []byte, limits ArtifactContractLimits) (*CanonicalTensorManifest, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	var manifest CanonicalTensorManifest
	if err := decodeArtifactJSONStrict(data, limits, &manifest); err != nil {
		return nil, err
	}
	if err := manifest.Validate(limits); err != nil {
		return nil, err
	}
	return &manifest, nil
}
