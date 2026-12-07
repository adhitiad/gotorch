package interop

import (
	"encoding/json"
	"os"

	"context"
	"path/filepath"
	"strings"
	"testing"
)

func TestReadModelBundlePlan(t *testing.T) {
	ctx := context.Background()
	plan := tinyLlamaPlan(t, nil)
	srcDir := t.TempDir()
	entries := hfEntries(t, true, false)
	defer closeEntries(entries)
	index := writeTwoShards(t, srcDir, entries)
	model, _, err := BuildAndLoadDecoderOnlyModel(ctx, plan, srcDir, index, ModelBuildOptions{})
	if err != nil {
		t.Fatalf("BuildAndLoadDecoderOnlyModel: %v", err)
	}
	defer model.Close()
	dir := filepath.Join(t.TempDir(), "bundle")
	if _, err := ExportDecoderOnlyModel(plan, model, dir, ExportOptions{Revision: "plan-rev"}); err != nil {
		t.Fatalf("ExportDecoderOnlyModel: %v", err)
	}
	manifest, loadedPlan, err := ReadModelBundlePlan(dir)
	if err != nil {
		t.Fatalf("ReadModelBundlePlan: %v", err)
	}
	if manifest.Revision != "plan-rev" || loadedPlan.VocabularySize != plan.VocabularySize {
		t.Fatalf("manifest/plan mismatch: %+v %+v", manifest, loadedPlan)
	}
	if _, _, err := ReadModelBundlePlan(t.TempDir()); err == nil {
		t.Fatal("missing bundle must fail")
	}
	if _, _, err := ReadModelBundlePlan(""); err == nil {
		t.Fatal("empty directory must fail")
	}
}

func TestReadModelBundlePlanChecksumMismatch(t *testing.T) {
	ctx := context.Background()
	plan := tinyLlamaPlan(t, nil)
	srcDir := t.TempDir()
	entries := hfEntries(t, true, false)
	defer closeEntries(entries)
	index := writeTwoShards(t, srcDir, entries)
	model, _, err := BuildAndLoadDecoderOnlyModel(ctx, plan, srcDir, index, ModelBuildOptions{})
	if err != nil {
		t.Fatalf("BuildAndLoadDecoderOnlyModel: %v", err)
	}
	defer model.Close()
	dir := filepath.Join(t.TempDir(), "bundle")
	if _, err := ExportDecoderOnlyModel(plan, model, dir, ExportOptions{Revision: "plan-rev"}); err != nil {
		t.Fatalf("ExportDecoderOnlyModel: %v", err)
	}
	// Tamper with config.json after export.
	cfgPath := filepath.Join(dir, ModelBundleConfigFile)
	data, err := os.ReadFile(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	data = append(data, ' ')
	if err := os.WriteFile(cfgPath, data, 0o644); err != nil {
		t.Fatal(err)
	}
	_, _, err = ReadModelBundlePlan(dir)
	if err == nil {
		t.Fatal("tampered bundle must fail checksum verification")
	}
}

func TestReadModelBundlePlanRejectsMaliciousMetadata(t *testing.T) {
	ctx := context.Background()
	plan := tinyLlamaPlan(t, nil)
	srcDir := t.TempDir()
	entries := hfEntries(t, true, false)
	defer closeEntries(entries)
	index := writeTwoShards(t, srcDir, entries)
	model, _, err := BuildAndLoadDecoderOnlyModel(ctx, plan, srcDir, index, ModelBuildOptions{})
	if err != nil {
		t.Fatalf("BuildAndLoadDecoderOnlyModel: %v", err)
	}
	defer model.Close()
	dir := filepath.Join(t.TempDir(), "bundle")
	if _, err := ExportDecoderOnlyModel(plan, model, dir, ExportOptions{Revision: "plan-rev"}); err != nil {
		t.Fatalf("ExportDecoderOnlyModel: %v", err)
	}

	t.Run("checksum path traversal key", func(t *testing.T) {
		badDir := filepath.Join(t.TempDir(), "bad")
		copyBundleDir(t, dir, badDir)
		manifestPath := filepath.Join(badDir, ModelBundleManifestFile)
		raw, err := os.ReadFile(manifestPath)
		if err != nil {
			t.Fatal(err)
		}
		var manifest ModelLoadManifest
		if err := json.Unmarshal(raw, &manifest); err != nil {
			t.Fatal(err)
		}
		manifest.Checksums["../evil"] = "sha256:" + strings.Repeat("0", 64)
		updated, err := json.Marshal(manifest)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(manifestPath, updated, 0o644); err != nil {
			t.Fatal(err)
		}
		if _, _, err := ReadModelBundlePlan(badDir); err == nil {
			t.Fatal("traversal checksum key must be rejected")
		}
	})

	t.Run("invalid checksum format", func(t *testing.T) {
		badDir := filepath.Join(t.TempDir(), "bad")
		copyBundleDir(t, dir, badDir)
		manifestPath := filepath.Join(badDir, ModelBundleManifestFile)
		raw, err := os.ReadFile(manifestPath)
		if err != nil {
			t.Fatal(err)
		}
		var manifest ModelLoadManifest
		if err := json.Unmarshal(raw, &manifest); err != nil {
			t.Fatal(err)
		}
		manifest.Checksums[ModelBundleConfigFile] = "md5:bad"
		updated, err := json.Marshal(manifest)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(manifestPath, updated, 0o644); err != nil {
			t.Fatal(err)
		}
		if _, _, err := ReadModelBundlePlan(badDir); err == nil {
			t.Fatal("invalid checksum format must be rejected")
		}
	})
}

func copyBundleDir(t *testing.T, src, dst string) {
	t.Helper()
	if err := os.MkdirAll(dst, 0o755); err != nil {
		t.Fatal(err)
	}
	entries, err := os.ReadDir(src)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		data, err := os.ReadFile(filepath.Join(src, e.Name()))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dst, e.Name()), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
}
