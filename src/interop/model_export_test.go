package interop

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/peft"
	"github.com/adhitiad/gotorch/src/transformer"
)

func TestExportLoadBundleRoundTripWithAdapter(t *testing.T) {
	ctx := context.Background()
	plan := tinyLlamaPlan(t, nil)
	srcDir := t.TempDir()
	entries := hfEntries(t, true, false)
	defer closeEntries(entries)
	index := writeTwoShards(t, srcDir, entries)
	model, _, err := BuildAndLoadDecoderOnlyModel(ctx, plan, srcDir, index, ModelBuildOptions{})
	if err != nil {
		t.Fatalf("BuildAndLoad: %v", err)
	}
	defer model.Close()

	adapter, err := peft.NewAdapter("adapter")
	if err != nil {
		t.Fatal(err)
	}
	defer adapter.Close()
	injectOpts := peft.InjectLoRAOptions{Rank: 2, Alpha: 4, DType: dtype.Float32, RNG: nn.NewRNG(11)}
	if _, err := peft.InjectLoRAIntoDecoderOnly(model, adapter, injectOpts); err != nil {
		t.Fatalf("InjectLoRA: %v", err)
	}
	// Perturbasi B wrapper pertama agar adapter membawa sinyal.
	wrappers := adapter.Wrappers()
	if len(wrappers) == 0 {
		t.Fatal("no wrappers injected")
	}
	if err := wrappers[0].B.Update(func(values []float64) ([]float64, error) {
		for i := range values {
			values[i] += 0.03
		}
		return values, nil
	}); err != nil {
		t.Fatal(err)
	}
	want := forwardDecoderOnly(t, model, []int64{1, 4, 2, 7})

	// Aset tokenizer kecil untuk disalin ke bundle.
	tokenizerSrc := filepath.Join(srcDir, "vocab.json")
	if err := os.WriteFile(tokenizerSrc, []byte(`{"[BOS]":0,"[EOS]":1}`), 0o644); err != nil {
		t.Fatal(err)
	}
	bundleDir := filepath.Join(t.TempDir(), "bundle")
	manifest, err := ExportDecoderOnlyModel(plan, model, bundleDir, ExportOptions{
		Revision:       "rev-test-1",
		TokenizerFiles: []string{tokenizerSrc},
		Adapter:        adapter,
	})
	if err != nil {
		t.Fatalf("ExportDecoderOnlyModel: %v", err)
	}
	if manifest.Adapter == nil || manifest.Adapter.File != ModelBundleAdapterFile || manifest.Adapter.Rank != 2 {
		t.Fatalf("manifest adapter info wrong: %+v", manifest.Adapter)
	}
	for _, name := range []string{ModelBundleConfigFile, ModelBundleGenerationFile, ModelBundleWeightsFile, ModelBundleAdapterFile, ModelBundleManifestFile, "vocab.json"} {
		if _, err := os.Stat(filepath.Join(bundleDir, name)); err != nil {
			t.Fatalf("bundle missing %s: %v", name, err)
		}
	}

	loaded, loadedAdapter, loadedManifest, err := LoadModelBundle(ctx, bundleDir, &injectOpts)
	if err != nil {
		t.Fatalf("LoadModelBundle: %v", err)
	}
	defer loaded.Close()
	defer loadedAdapter.Close()
	if loadedManifest.Adapter == nil || loadedManifest.Revision != "rev-test-1" {
		t.Fatalf("loaded manifest wrong: %+v", loadedManifest)
	}
	got := forwardDecoderOnly(t, loaded, []int64{1, 4, 2, 7})
	for i := range want {
		if diff := got[i] - want[i]; diff > 1e-5 || diff < -1e-5 {
			t.Fatalf("bundle parity mismatch at %d: got %v want %v", i, got[i], want[i])
		}
	}

	// Merge pada kedua adapter menghasilkan forward yang sama.
	if err := adapter.Merge(); err != nil {
		t.Fatal(err)
	}
	if err := loadedAdapter.Merge(); err != nil {
		t.Fatal(err)
	}
	mergedWant := forwardDecoderOnly(t, model, []int64{1, 4, 2, 7})
	mergedGot := forwardDecoderOnly(t, loaded, []int64{1, 4, 2, 7})
	for i := range mergedWant {
		if diff := mergedGot[i] - mergedWant[i]; diff > 1e-5 || diff < -1e-5 {
			t.Fatalf("merged parity mismatch at %d: got %v want %v", i, mergedGot[i], mergedWant[i])
		}
	}
}

func TestLoadModelBundleErrors(t *testing.T) {
	ctx := context.Background()
	plan := tinyLlamaPlan(t, nil)
	srcDir := t.TempDir()
	entries := hfEntries(t, true, false)
	defer closeEntries(entries)
	index := writeTwoShards(t, srcDir, entries)
	model, _, err := BuildAndLoadDecoderOnlyModel(ctx, plan, srcDir, index, ModelBuildOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	adapter, err := peft.NewAdapter("adapter")
	if err != nil {
		t.Fatal(err)
	}
	defer adapter.Close()
	injectOpts := peft.InjectLoRAOptions{Rank: 2, Alpha: 4, DType: dtype.Float32, RNG: nn.NewRNG(11)}
	if _, err := peft.InjectLoRAIntoDecoderOnly(model, adapter, injectOpts); err != nil {
		t.Fatal(err)
	}
	bundleDir := filepath.Join(t.TempDir(), "bundle")
	if _, err := ExportDecoderOnlyModel(plan, model, bundleDir, ExportOptions{Adapter: adapter}); err != nil {
		t.Fatal(err)
	}
	// Adapter tanpa opsi injeksi harus gagal eksplisit.
	if _, _, _, err := LoadModelBundle(ctx, bundleDir, nil); err == nil {
		t.Fatal("loading adapter bundle without injection options must fail")
	}
	// State adapter korup harus gagal.
	if err := os.WriteFile(filepath.Join(bundleDir, ModelBundleAdapterFile), []byte("garbage"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, _, err := LoadModelBundle(ctx, bundleDir, &injectOpts); err == nil {
		t.Fatal("corrupt adapter state must fail loading")
	}
}

func TestExportRejectsQuantizedModel(t *testing.T) {
	plan := tinyLlamaPlan(t, nil)
	desc, _ := transformer.LookupArchitecture("decoder-only", 0)
	cfg := transformer.ModelConfig{
		VocabularySize: 11, HiddenDim: 8, Layers: 1, QueryHeads: 2, KeyValueHeads: 1,
		IntermediateDim: 16, MaxSeqLen: 16, DType: dtype.Float32, RNG: nn.NewRNG(1),
	}
	model, err := transformer.NewDecoderOnlyModel("model", desc, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	if _, err := transformer.QuantizeDecoderOnlyModel(model, transformer.QuantizedLinearConfig{Format: transformer.QuantizedFormatInt8}); err != nil {
		t.Fatal(err)
	}
	if _, err := ExportDecoderOnlyModel(plan, model, filepath.Join(t.TempDir(), "out"), ExportOptions{}); err == nil {
		t.Fatal("exporting a quantized model as dense weights must be rejected")
	}
}
