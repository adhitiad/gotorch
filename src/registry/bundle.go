package registry

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
)

// Bundle adalah hasil load/validasi bundle model yang terdaftar.
type Bundle struct {
	Entry    Entry                      `json:"entry"`
	Manifest *interop.ModelLoadManifest `json:"manifest"`
	Plan     *interop.HuggingFacePlan   `json:"plan"`
}

// LoadBundle memuat dan memvalidasi bundle model dari entry registry.
// Manifest bundle, checksum, config, dan plan divalidasi end-to-end lewat
// interop.ReadModelBundlePlan tanpa memuat bobot tensor.
func LoadBundle(reg *Registry, name, registryPath string, limits Limits) (Bundle, error) {
	if err := limits.Validate(); err != nil {
		return Bundle{}, err
	}
	if reg == nil {
		return Bundle{}, fmt.Errorf("%w: nil model registry", errs.ErrInvalidArgument)
	}
	entry, ok := reg.Lookup(name)
	if !ok {
		return Bundle{}, fmt.Errorf("%w: unknown model %q", errs.ErrUnsupportedOperation, name)
	}
	if entry.Manifest == "" {
		return Bundle{}, fmt.Errorf("%w: model %q has no manifest", errs.ErrInvalidArgument, name)
	}
	base, err := registryBase(registryPath)
	if err != nil {
		return Bundle{}, err
	}
	modelDir, err := containedPath(base, entry.Directory)
	if err != nil {
		return Bundle{}, err
	}
	manifestPath, err := containedPath(modelDir, entry.Manifest)
	if err != nil {
		return Bundle{}, err
	}
	_ = manifestPath
	manifest, plan, err := interop.ReadModelBundlePlan(modelDir)
	if err != nil {
		return Bundle{}, err
	}
	return Bundle{Entry: entry, Manifest: manifest, Plan: plan}, nil
}
