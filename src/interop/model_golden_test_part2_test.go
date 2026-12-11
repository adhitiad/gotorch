package interop

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func copyBundleForRobustness(t *testing.T, srcDir, dstDir string) {
	t.Helper()
	entries, err := os.ReadDir(srcDir)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(dstDir, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		if e.IsDir() {
			t.Fatalf("unexpected subdir %s in bundle", e.Name())
		}
		data, err := os.ReadFile(filepath.Join(srcDir, e.Name()))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dstDir, e.Name()), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// TestLoadBundleRobustness adalah tests kegagalan jalur bundle T6.8:
// context ter-cancel, shard terpotong, shard traversal, manifest korup —
// semuanya harus gagal eksplisit tanpa model parsial.
func TestLoadBundleRobustness(t *testing.T) {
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
	root := t.TempDir()
	bundleDir := filepath.Join(root, "bundle")
	if _, err := ExportDecoderOnlyModel(plan, model, bundleDir, ExportOptions{}); err != nil {
		t.Fatalf("Export: %v", err)
	}
	// Sanity: bundle utuh dapat dimuat.
	probeDir := filepath.Join(root, "probe")
	copyBundleForRobustness(t, bundleDir, probeDir)
	loaded, _, _, err := LoadModelBundle(ctx, probeDir, nil)
	if err != nil {
		t.Fatalf("LoadModelBundle intact: %v", err)
	}
	_ = loaded.Close()

	t.Run("cancelled context", func(t *testing.T) {
		dir := filepath.Join(root, "cancelled")
		copyBundleForRobustness(t, bundleDir, dir)
		cctx, cancel := context.WithCancel(ctx)
		cancel()
		if _, _, _, err := LoadModelBundle(cctx, dir, nil); err == nil {
			t.Fatal("cancelled context must fail bundle load")
		}
	})
	t.Run("truncated shard", func(t *testing.T) {
		dir := filepath.Join(root, "truncated")
		copyBundleForRobustness(t, bundleDir, dir)
		weightsPath := filepath.Join(dir, ModelBundleWeightsFile)
		data, err := os.ReadFile(weightsPath)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(weightsPath, data[:len(data)/2], 0o644); err != nil {
			t.Fatal(err)
		}
		if _, _, _, err := LoadModelBundle(ctx, dir, nil); err == nil {
			t.Fatal("truncated shard must fail bundle load")
		}
	})
	t.Run("traversal shard name", func(t *testing.T) {
		dir := filepath.Join(root, "traversal")
		copyBundleForRobustness(t, bundleDir, dir)
		// Berkas valid di luar direktori bundle tidak boleh dibaca.
		parentWeights, err := os.ReadFile(filepath.Join(bundleDir, ModelBundleWeightsFile))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(root, "evil.safetensors"), parentWeights, 0o644); err != nil {
			t.Fatal(err)
		}
		manifestPath := filepath.Join(dir, ModelBundleManifestFile)
		raw, err := os.ReadFile(manifestPath)
		if err != nil {
			t.Fatal(err)
		}
		var manifest ModelLoadManifest
		if err := json.Unmarshal(raw, &manifest); err != nil {
			t.Fatal(err)
		}
		manifest.WeightShards = []string{"../evil.safetensors"}
		out, err := json.Marshal(manifest)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(manifestPath, out, 0o644); err != nil {
			t.Fatal(err)
		}
		if _, _, _, err := LoadModelBundle(ctx, dir, nil); err == nil {
			t.Fatal("traversal shard name must be rejected even when the parent file exists")
		}
	})
	t.Run("corrupt manifest", func(t *testing.T) {
		dir := filepath.Join(root, "corrupt")
		copyBundleForRobustness(t, bundleDir, dir)
		if err := os.WriteFile(filepath.Join(dir, ModelBundleManifestFile), []byte("{not json"), 0o644); err != nil {
			t.Fatal(err)
		}
		if _, _, _, err := LoadModelBundle(ctx, dir, nil); err == nil {
			t.Fatal("corrupt manifest must fail bundle load")
		}
	})
	t.Run("missing shard file", func(t *testing.T) {
		dir := filepath.Join(root, "missing")
		copyBundleForRobustness(t, bundleDir, dir)
		if err := os.Remove(filepath.Join(dir, ModelBundleWeightsFile)); err != nil {
			t.Fatal(err)
		}
		if _, _, _, err := LoadModelBundle(ctx, dir, nil); err == nil {
			t.Fatal("missing shard file must fail bundle load")
		}
	})
}
