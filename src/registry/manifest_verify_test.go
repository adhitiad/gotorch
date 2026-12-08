package registry_test

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/registry"
	"github.com/adhitiad/gotorch/src/transformer"
)

func makeBundleDir(t *testing.T) string {
	t.Helper()
	arch, err := interop.ValidateHuggingFaceArchitecture("llama", "LlamaForCausalLM", dtype.Float32)
	if err != nil {
		t.Fatal(err)
	}
	plan := &interop.HuggingFacePlan{Architecture: arch, DType: dtype.Float32, VocabularySize: 11, ModelDim: 8, HiddenDim: 16, QueryHeads: 2, KeyValueHeads: 1, HeadDim: 4, Layers: 1, MaxPositionEmbeddings: 16, RoPETheta: 10000}
	desc, ok := transformer.LookupArchitecture("decoder-only", 0)
	if !ok {
		t.Fatal("missing descriptor")
	}
	model, err := transformer.NewDecoderOnlyModel("smoke", desc, transformer.ModelConfig{VocabularySize: 11, HiddenDim: 8, Layers: 1, QueryHeads: 2, KeyValueHeads: 1, IntermediateDim: 16, MaxSeqLen: 16, RoPETheta: 10000, DType: dtype.Float32, RNG: nn.NewRNG(1)})
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	dir := filepath.Join(t.TempDir(), "model")
	if _, err := interop.ExportDecoderOnlyModel(plan, model, dir, interop.ExportOptions{Revision: "smoke-rev"}); err != nil {
		t.Fatal(err)
	}
	return dir
}

func TestResolveByNameAliasAndRevision(t *testing.T) {
	reg := registry.NewRegistry()
	entry := validEntry()
	entry.Revision = "rev-001"
	entry.Aliases = []string{"llama"}
	if err := reg.Add(entry); err != nil {
		t.Fatal(err)
	}
	if got, ok := reg.Resolve("llama-local"); !ok || got.Name != "llama-local" {
		t.Fatalf("name resolve = %+v %v", got, ok)
	}
	if got, ok := reg.Resolve("llama"); !ok || got.Name != "llama-local" {
		t.Fatalf("alias resolve = %+v %v", got, ok)
	}
	if got, ok := reg.Resolve("llama-local@rev-001"); !ok || got.Name != "llama-local" {
		t.Fatalf("revision resolve = %+v %v", got, ok)
	}
	if _, ok := reg.Resolve("missing"); ok {
		t.Fatal("missing ref resolved")
	}
}

func TestVerifyManifestBundleEndToEnd(t *testing.T) {
	modelDir := makeBundleDir(t)
	root := t.TempDir()
	// Move model dir under registry root.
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
	report, err := registry.Verify(reg, "bundle-model", regPath, registry.DefaultLimits())
	if err != nil {
		t.Fatalf("Verify: %v", err)
	}
	for _, p := range report.Problems {
		if p.Code == registry.ProblemManifestMissing || p.Code == registry.ProblemManifestInvalid {
			t.Fatalf("unexpected manifest problem: %+v", report.Problems)
		}
	}
}

func TestVerifyManifestMissingOrInvalid(t *testing.T) {
	root := t.TempDir()
	modelDir := filepath.Join(root, "model")
	if err := os.MkdirAll(modelDir, 0o700); err != nil {
		t.Fatal(err)
	}
	reg := registry.NewRegistry()
	entry := registry.Entry{Name: "bad", Version: "1.0.0", Directory: "model", Description: "bad", Manifest: "model-manifest.json"}
	if err := reg.Add(entry); err != nil {
		t.Fatal(err)
	}
	regPath := filepath.Join(root, "models.json")
	if err := registry.WriteFile(regPath, reg, registry.DefaultLimits()); err != nil {
		t.Fatal(err)
	}
	report, err := registry.Verify(reg, "bad", regPath, registry.DefaultLimits())
	if err != nil {
		t.Fatalf("Verify: %v", err)
	}
	if report.OK {
		t.Fatalf("expected problems, got %+v", report)
	}
	hasMissing := false
	for _, p := range report.Problems {
		if p.Code == registry.ProblemManifestMissing {
			hasMissing = true
		}
	}
	if !hasMissing {
		t.Fatalf("missing manifest problem not found: %+v", report.Problems)
	}

	// invalid manifest content
	if err := os.WriteFile(filepath.Join(modelDir, "model-manifest.json"), []byte("{not json"), 0o600); err != nil {
		t.Fatal(err)
	}
	report, err = registry.Verify(reg, "bad", regPath, registry.DefaultLimits())
	if err != nil {
		t.Fatalf("Verify: %v", err)
	}
	hasInvalid := false
	for _, p := range report.Problems {
		if p.Code == registry.ProblemManifestInvalid {
			hasInvalid = true
		}
	}
	if !hasInvalid {
		t.Fatalf("invalid manifest problem not found: %+v", report.Problems)
	}
}

func TestImmutableRevisionAddConflict(t *testing.T) {
	reg := registry.NewRegistry()
	e1 := validEntry()
	e1.Revision = "rev-1"
	if err := reg.Add(e1); err != nil {
		t.Fatal(err)
	}
	// Same name cannot be added again (immutable entry slot).
	e2 := e1.Clone()
	e2.Description = "changed"
	if err := reg.Add(e2); err == nil {
		t.Fatal("expected duplicate name error")
	}
	// Same revision across different names is rejected.
	e3 := validEntry()
	e3.Name = "other-model"
	e3.Directory = "other"
	e3.Revision = "rev-1"
	if err := reg.Add(e3); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("expected ErrInvalidArgument, got %v", err)
	}
}

func TestVerifyManifestBundleDetectsTamper(t *testing.T) {
	modelDir := makeBundleDir(t)
	root := t.TempDir()
	target := filepath.Join(root, "model")
	if err := os.Rename(modelDir, target); err != nil {
		t.Fatal(err)
	}
	// Tamper with config after export so bundle checksum/manifest validation fails.
	if err := os.WriteFile(filepath.Join(target, interop.ModelBundleConfigFile), []byte("{}"), 0o600); err != nil {
		t.Fatal(err)
	}
	entry := registry.Entry{Name: "bundle-model", Version: "1.0.0", Directory: "model", Description: "Bundle model", Manifest: interop.ModelBundleManifestFile}
	reg := registry.NewRegistry()
	if err := reg.Add(entry); err != nil {
		t.Fatal(err)
	}
	regPath := filepath.Join(root, "models.json")
	if err := registry.WriteFile(regPath, reg, registry.DefaultLimits()); err != nil {
		t.Fatal(err)
	}
	report, err := registry.Verify(reg, "bundle-model", regPath, registry.DefaultLimits())
	if err != nil {
		// Tamper may be caught by model inspection before manifest validation;
		// either path is an end-to-end rejection.
		return
	}
	hasInvalid := false
	for _, p := range report.Problems {
		if p.Code == registry.ProblemManifestInvalid {
			hasInvalid = true
		}
	}
	if !hasInvalid {
		t.Fatalf("expected manifest_invalid problem, got %+v", report.Problems)
	}
}
