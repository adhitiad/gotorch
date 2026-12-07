package interop

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/adhitiad/gotorch/src/errs"
)

// ReadModelBundlePlan membaca dan memvalidasi manifest, config.json, dan
// generation_config.json dari bundle tanpa memuat bobot. Hasilnya dapat
// dipakai untuk merencanakan serving sebelum alokasi model.
func ReadModelBundlePlan(dir string) (*ModelLoadManifest, *HuggingFacePlan, error) {
	if dir == "" {
		return nil, nil, fmt.Errorf("%w: empty model bundle directory", errs.ErrInvalidArgument)
	}
	manifestData, err := readBoundedFile(filepath.Join(dir, ModelBundleManifestFile), maxBundleFileBytes)
	if err != nil {
		return nil, nil, err
	}
	var manifest ModelLoadManifest
	if err := json.Unmarshal(manifestData, &manifest); err != nil {
		return nil, nil, fmt.Errorf("%w: decode model manifest: %v", errs.ErrInvalidSerialization, err)
	}
	if err := manifest.Validate(); err != nil {
		return nil, nil, err
	}
	if err := verifyBundleChecksums(dir, manifest.Checksums); err != nil {
		return nil, nil, err
	}
	config, err := ReadHuggingFaceConfigFile(filepath.Join(dir, ModelBundleConfigFile), DefaultHuggingFaceLimits())
	if err != nil {
		return nil, nil, err
	}
	var generationMetadata *HuggingFaceGenerationMetadata
	if data, rerr := readBoundedFile(filepath.Join(dir, ModelBundleGenerationFile), maxBundleFileBytes); rerr == nil {
		generationMetadata, err = ParseHuggingFaceGeneration(data, DefaultHuggingFaceLimits())
		if err != nil {
			return nil, nil, err
		}
	} else if !os.IsNotExist(rerr) {
		return nil, nil, rerr
	}
	plan, err := ResolveHuggingFacePlan(config, generationMetadata)
	if err != nil {
		return nil, nil, err
	}
	return &manifest, plan, nil
}
