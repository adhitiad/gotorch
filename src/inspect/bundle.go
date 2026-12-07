package inspect

import (
	"fmt"
	"os"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
)

// BundleInfo adalah hasil verifikasi offline satu bundle model.
type BundleInfo struct {
	Directory       string            `json:"directory"`
	Verified        bool              `json:"verified"`
	Architecture    string            `json:"architecture"`
	DType           string            `json:"dtype"`
	Revision        string            `json:"revision,omitempty"`
	WeightShards    []string          `json:"weight_shards,omitempty"`
	TokenizerAssets []string          `json:"tokenizer_assets,omitempty"`
	Checksums       map[string]string `json:"checksums,omitempty"`
	InferenceModes  []string          `json:"inference_modes,omitempty"`
}

// Bundle memverifikasi manifest/checksum bundle model secara offline tanpa
// memuat bobot tensor.
func Bundle(dir string) (BundleInfo, error) {
	info := BundleInfo{Directory: dir}
	if err := validateDirectory(dir); err != nil {
		return info, err
	}
	stat, err := os.Stat(dir)
	if err != nil {
		return info, fmt.Errorf("inspect bundle directory: %w", err)
	}
	if !stat.IsDir() {
		return info, fmt.Errorf("%w: bundle path %q is not a directory", errs.ErrInvalidArgument, dir)
	}
	manifest, plan, err := interop.ReadModelBundlePlan(dir)
	if err != nil {
		return info, err
	}
	info.Verified = true
	info.Architecture = plan.Architecture.ModelType
	info.DType = plan.DType.String()
	info.Revision = manifest.Revision
	info.WeightShards = append([]string(nil), manifest.WeightShards...)
	info.TokenizerAssets = append([]string(nil), manifest.TokenizerAssets...)
	info.InferenceModes = append([]string(nil), manifest.InferenceModes...)
	if len(manifest.Checksums) > 0 {
		info.Checksums = make(map[string]string, len(manifest.Checksums))
		for k, v := range manifest.Checksums {
			info.Checksums[k] = v
		}
	}
	return info, nil
}
