package interop

import (
	"fmt"
	"path/filepath"

	"github.com/adhitiad/gotorch/src/errs"
)

// CanonicalTensorManifest mengubah hasil resolusi menjadi manifest
// tensor kanonik TASK_38 dengan batas kontrak default. Berkas config
// dan tokenizer yang dinyatakan ditambahkan dari direktori checkpoint
// (ukuran dibaca dari disk); nama yang sama dengan berkas shard atau
// satu sama lain adalah error, bukan entri duplikat.
func (r *CheckpointIndexResolution) CanonicalTensorManifest(artifactID string, architecture *ArtifactArchitectureRef, tokenizer *ArtifactTokenizerRef, configFiles []string) (*CanonicalTensorManifest, error) {
	if r == nil {
		return nil, fmt.Errorf("%w: nil checkpoint index resolution", errs.ErrInvalidArgument)
	}
	limits := DefaultArtifactContractLimits()
	files := append([]ArtifactFile(nil), r.files...)
	declared := make(map[string]struct{}, len(files))
	for _, f := range files {
		declared[f.Name] = struct{}{}
	}
	addFile := func(name string, role ArtifactFileRole) error {
		if err := validateArtifactContractString(name, limits.MaxStringBytes, "checkpoint manifest file", false); err != nil {
			return err
		}
		if err := validateShardFileName(name); err != nil {
			return err
		}
		if _, dup := declared[name]; dup {
			return fmt.Errorf("%w: checkpoint manifest file %q is declared more than once", errs.ErrInvalidArgument, name)
		}
		size, exists, err := checkpointStatRegularFile(filepath.Join(r.Directory, name))
		if err != nil {
			return err
		}
		if !exists {
			return fmt.Errorf("%w: checkpoint manifest file %q does not exist in checkpoint directory", errs.ErrInvalidArgument, name)
		}
		declared[name] = struct{}{}
		files = append(files, ArtifactFile{Name: name, Role: role, SizeBytes: size})
		return nil
	}
	for _, name := range configFiles {
		if err := addFile(name, ArtifactFileRoleConfig); err != nil {
			return nil, err
		}
	}
	var tokenizerCopy *ArtifactTokenizerRef
	if tokenizer != nil {
		copyValue := *tokenizer
		copyValue.Files = append([]string(nil), tokenizer.Files...)
		tokenizerCopy = &copyValue
		for _, name := range tokenizer.Files {
			if err := addFile(name, ArtifactFileRoleTokenizer); err != nil {
				return nil, err
			}
		}
	}
	var architectureCopy *ArtifactArchitectureRef
	if architecture != nil {
		copyValue := *architecture
		architectureCopy = &copyValue
	}
	tensors := make([]CanonicalTensor, len(r.tensors))
	for i := range r.tensors {
		tensors[i] = r.tensors[i].clone()
	}
	manifest := CanonicalTensorManifest{
		SchemaVersion: CanonicalTensorManifestSchemaVersion,
		ArtifactID:    artifactID,
		Format:        ArtifactFormatSafetensors,
		FormatVersion: "1",
		Architecture:  architectureCopy,
		ConfigFiles:   append([]string(nil), configFiles...),
		Tokenizer:     tokenizerCopy,
		Files:         files,
		Tensors:       tensors,
	}
	canonical, err := manifest.Canonicalize(limits)
	if err != nil {
		return nil, err
	}
	return &canonical, nil
}
