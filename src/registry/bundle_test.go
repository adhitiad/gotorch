package registry_test

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/registry"
)

func TestLoadBundle(t *testing.T) {
	modelDir := makeBundleDir(t)
	root := t.TempDir()
	target := filepath.Join(root, "model")
	if err := os.Rename(modelDir, target); err != nil {
		t.Fatal(err)
	}
	entry := registry.Entry{
		Name:        "bundle-model",
		Version:     "1.0.0",
		Directory:   "model",
		Description: "Bundle model",
		Manifest:    interop.ModelBundleManifestFile,
	}
	reg := registry.NewRegistry()
	if err := reg.Add(entry); err != nil {
		t.Fatal(err)
	}
	regPath := filepath.Join(root, "models.json")
	if err := registry.WriteFile(regPath, reg, registry.DefaultLimits()); err != nil {
		t.Fatal(err)
	}
	bundle, err := registry.LoadBundle(reg, "bundle-model", regPath, registry.DefaultLimits())
	if err != nil {
		t.Fatalf("LoadBundle: %v", err)
	}
	if bundle.Manifest == nil || bundle.Plan == nil || bundle.Entry.Name != "bundle-model" {
		t.Fatalf("bundle=%+v", bundle)
	}
	if bundle.Plan.Architecture.ModelType != "llama" {
		t.Fatalf("plan=%+v", bundle.Plan)
	}
}

func TestLoadBundleRejectsMissingManifest(t *testing.T) {
	root := t.TempDir()
	reg := registry.NewRegistry()
	entry := validEntry()
	entry.Directory = "model"
	if err := os.MkdirAll(filepath.Join(root, "model"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := reg.Add(entry); err != nil {
		t.Fatal(err)
	}
	regPath := filepath.Join(root, "models.json")
	if err := registry.WriteFile(regPath, reg, registry.DefaultLimits()); err != nil {
		t.Fatal(err)
	}
	_, err := registry.LoadBundle(reg, entry.Name, regPath, registry.DefaultLimits())
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("err=%v", err)
	}
}
