package interop

import (
	"encoding/json"
	"fmt"
	"sort"
)

// canonicalize mengembalikan salinan record framework yang terurut kanonik
// dan sudah tervalidasi, mengikuti pola record konversi PyTorch.
func (r FrameworkConversionRecord) canonicalize(limits ArtifactContractLimits) (FrameworkConversionRecord, error) {
	result := r
	result.Converter.Dependencies = append([]PyTorchConversionDependency(nil), r.Converter.Dependencies...)
	result.Output.NondeterministicMetadata = append([]string(nil), r.Output.NondeterministicMetadata...)
	result.Source.Files = append([]FrameworkSourceFile(nil), r.Source.Files...)
	result.NameMappings = append([]FrameworkNameMapping(nil), r.NameMappings...)
	result.SkippedKeys = append([]PyTorchSkippedKey(nil), r.SkippedKeys...)
	if r.Aliases != nil {
		result.Aliases = make([]PyTorchConversionAlias, len(r.Aliases))
		for i := range r.Aliases {
			result.Aliases[i] = r.Aliases[i]
			result.Aliases[i].Tensors = append([]string(nil), r.Aliases[i].Tensors...)
		}
	}
	sort.Slice(result.Converter.Dependencies, func(i, j int) bool {
		return result.Converter.Dependencies[i].Name < result.Converter.Dependencies[j].Name
	})
	sort.Strings(result.Output.NondeterministicMetadata)
	sort.Slice(result.Source.Files, func(i, j int) bool { return result.Source.Files[i].Name < result.Source.Files[j].Name })
	sort.Slice(result.NameMappings, func(i, j int) bool { return result.NameMappings[i].SourceName < result.NameMappings[j].SourceName })
	sort.Slice(result.SkippedKeys, func(i, j int) bool { return result.SkippedKeys[i].Key < result.SkippedKeys[j].Key })
	sort.Slice(result.Aliases, func(i, j int) bool { return result.Aliases[i].AliasID < result.Aliases[j].AliasID })
	for i := range result.Aliases {
		sort.Strings(result.Aliases[i].Tensors)
	}
	manifest, err := r.Manifest.Canonicalize(limits)
	if err != nil {
		return FrameworkConversionRecord{}, err
	}
	result.Manifest = manifest
	tensorManifest, err := r.TensorManifest.Canonicalize(limits)
	if err != nil {
		return FrameworkConversionRecord{}, err
	}
	result.TensorManifest = tensorManifest
	if err := result.Validate(limits); err != nil {
		return FrameworkConversionRecord{}, err
	}
	return result, nil
}

// MarshalFrameworkConversionRecord memvalidasi bentuk kanonik record dan
// menghasilkan JSON deterministik.
func MarshalFrameworkConversionRecord(r FrameworkConversionRecord, limits ArtifactContractLimits) ([]byte, error) {
	canonical, err := r.canonicalize(limits)
	if err != nil {
		return nil, err
	}
	data, err := json.Marshal(canonical)
	if err != nil {
		return nil, fmt.Errorf("marshal framework conversion record: %w", err)
	}
	return data, nil
}

// ParseFrameworkConversionRecord mengurai JSON record secara ketat (field
// asing dan kunci duplikat ditolak) lalu memvalidasi seluruh isinya.
func ParseFrameworkConversionRecord(data []byte, limits ArtifactContractLimits) (*FrameworkConversionRecord, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	var record FrameworkConversionRecord
	if err := decodeArtifactJSONStrict(data, limits, &record); err != nil {
		return nil, err
	}
	if err := record.Validate(limits); err != nil {
		return nil, err
	}
	return &record, nil
}
