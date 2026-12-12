package interop

import (
	"encoding/json"
	"fmt"
	"sort"
)

func artifactFilesEqual(a, b []ArtifactFile) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func artifactArchitectureEqual(a, b *ArtifactArchitectureRef) bool {
	if a == nil || b == nil {
		return a == nil && b == nil
	}
	return *a == *b
}

// canonicalize mengembalikan salinan record yang terurut kanonik dan sudah
// tervalidasi: seluruh daftar diurutkan dan kedua manifest TASK_38
// dikanonikkan.
func (r PyTorchConversionRecord) canonicalize(limits ArtifactContractLimits) (PyTorchConversionRecord, error) {
	result := r
	result.Converter.Dependencies = append([]PyTorchConversionDependency(nil), r.Converter.Dependencies...)
	result.Output.NondeterministicMetadata = append([]string(nil), r.Output.NondeterministicMetadata...)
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
	sort.Slice(result.SkippedKeys, func(i, j int) bool { return result.SkippedKeys[i].Key < result.SkippedKeys[j].Key })
	sort.Slice(result.Aliases, func(i, j int) bool { return result.Aliases[i].AliasID < result.Aliases[j].AliasID })
	for i := range result.Aliases {
		sort.Strings(result.Aliases[i].Tensors)
	}
	manifest, err := r.Manifest.Canonicalize(limits)
	if err != nil {
		return PyTorchConversionRecord{}, err
	}
	result.Manifest = manifest
	tensorManifest, err := r.TensorManifest.Canonicalize(limits)
	if err != nil {
		return PyTorchConversionRecord{}, err
	}
	result.TensorManifest = tensorManifest
	if err := result.Validate(limits); err != nil {
		return PyTorchConversionRecord{}, err
	}
	return result, nil
}

// MarshalPyTorchConversionRecord memvalidasi bentuk kanonik record dan
// menghasilkan JSON deterministik. Byte record yang sama selalu dihasilkan
// untuk record yang sama; produser eksternal tidak wajib memakai encoding ini,
// karena record tidak pernah dipakai sebagai digest artefak.
func MarshalPyTorchConversionRecord(r PyTorchConversionRecord, limits ArtifactContractLimits) ([]byte, error) {
	canonical, err := r.canonicalize(limits)
	if err != nil {
		return nil, err
	}
	data, err := json.Marshal(canonical)
	if err != nil {
		return nil, fmt.Errorf("marshal PyTorch conversion record: %w", err)
	}
	return data, nil
}

// ParsePyTorchConversionRecord mengurai JSON record secara ketat (field asing
// dan kunci duplikat ditolak) lalu memvalidasi seluruh isinya.
func ParsePyTorchConversionRecord(data []byte, limits ArtifactContractLimits) (*PyTorchConversionRecord, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	var record PyTorchConversionRecord
	if err := decodeArtifactJSONStrict(data, limits, &record); err != nil {
		return nil, err
	}
	if err := record.Validate(limits); err != nil {
		return nil, err
	}
	return &record, nil
}
