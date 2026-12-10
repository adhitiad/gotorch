package interop

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func writeCheckpointIndexFile(t *testing.T, dir string, weightMap map[string]string) {
	t.Helper()
	data, err := json.Marshal(map[string]any{"weight_map": weightMap})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, SafetensorsIndexFileName), data, 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestBuildAndLoadFromDirectorySingleFileForwardParity(t *testing.T) {
	dir := t.TempDir()
	entries := hfEntries(t, true, false)
	defer closeEntries(entries)
	writeCheckpointShardFile(t, dir, ModelBundleWeightsFile, entries)
	plan := tinyLlamaPlan(t, nil)

	model, report, resolution, err := BuildAndLoadDecoderOnlyModelFromDirectory(context.Background(), plan, dir, ModelBuildOptions{})
	if err != nil {
		t.Fatalf("BuildAndLoad...FromDirectory single: %v", err)
	}
	defer model.Close()
	if resolution.Layout != CheckpointLayoutSingleFile || report.LoadedKeys != 21 || report.LoadMode != "strict" {
		t.Fatalf("single load report/resolution = %+v / %+v", report, resolution)
	}
	manual := manualModelWithHFWeights(t, plan, entries, false)
	defer manual.Close()
	got := forwardDecoderOnly(t, model, []int64{1, 4, 2, 7})
	want := forwardDecoderOnly(t, manual, []int64{1, 4, 2, 7})
	if len(got) != len(want) {
		t.Fatalf("output lengths %d vs %d", len(got), len(want))
	}
	for i := range want {
		if diff := got[i] - want[i]; diff > 1e-5 || diff < -1e-5 {
			t.Fatalf("single-file parity mismatch at %d: got %v want %v", i, got[i], want[i])
		}
	}

	// Lifetime: parameter model adalah salinan yang dimiliki model,
	// sehingga menghapus berkas sumber setelah build tidak merusak
	// forward berikutnya.
	if err := os.Remove(filepath.Join(dir, ModelBundleWeightsFile)); err != nil {
		t.Fatal(err)
	}
	after := forwardDecoderOnly(t, model, []int64{1, 4, 2, 7})
	for i := range want {
		if after[i] != got[i] {
			t.Fatalf("forward after source removal differs at %d: %v vs %v", i, after[i], got[i])
		}
	}
}

func TestBuildAndLoadFromDirectoryShardedAndF16(t *testing.T) {
	dir := t.TempDir()
	entries := hfEntries(t, true, true)
	defer closeEntries(entries)
	half := len(entries) / 2
	shards := []string{"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}
	weightMap := map[string]string{}
	for i, shard := range shards {
		var part []SafetensorsWriteEntry
		if i == 0 {
			part = entries[:half]
		} else {
			part = entries[half:]
		}
		writeCheckpointShardFile(t, dir, shard, part)
		for _, entry := range part {
			weightMap[entry.Name] = shard
		}
	}
	writeCheckpointIndexFile(t, dir, weightMap)

	model, report, resolution, err := BuildAndLoadDecoderOnlyModelFromDirectory(context.Background(), tinyLlamaPlan(t, nil), dir, ModelBuildOptions{})
	if err != nil {
		t.Fatalf("BuildAndLoad...FromDirectory sharded: %v", err)
	}
	defer model.Close()
	if resolution.Layout != CheckpointLayoutSharded || len(resolution.Shards) != 2 {
		t.Fatalf("sharded resolution = %+v", resolution)
	}
	if report.SourceDTypes["float16"] != 1 || report.ConvertedKeys < 1 {
		t.Fatalf("f16 conversion report = %+v, want one float16 source converted", report)
	}
}

func TestBuildAndLoadFromDirectoryLayoutAndFormatRejections(t *testing.T) {
	plan := tinyLlamaPlan(t, nil)

	t.Run("neither layout", func(t *testing.T) {
		if _, _, _, err := BuildAndLoadDecoderOnlyModelFromDirectory(context.Background(), plan, t.TempDir(), ModelBuildOptions{}); !errors.Is(err, errs.ErrMissingWeights) {
			t.Fatalf("empty directory error = %v, want ErrMissingWeights", err)
		}
	})
	t.Run("only pytorch binary", func(t *testing.T) {
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "pytorch_model.bin"), []byte("PK\x03\x04 pickle-ish"), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, _, _, err := BuildAndLoadDecoderOnlyModelFromDirectory(context.Background(), plan, dir, ModelBuildOptions{}); !errors.Is(err, errs.ErrMissingWeights) {
			t.Fatalf("pytorch-only directory error = %v, want ErrMissingWeights", err)
		}
	})
	t.Run("both layouts ambiguous", func(t *testing.T) {
		dir := t.TempDir()
		entries := hfEntries(t, true, false)
		defer closeEntries(entries)
		writeCheckpointShardFile(t, dir, ModelBundleWeightsFile, entries)
		writeCheckpointIndexFile(t, dir, map[string]string{"model.embed_tokens.weight": ModelBundleWeightsFile})
		if _, _, _, err := BuildAndLoadDecoderOnlyModelFromDirectory(context.Background(), plan, dir, ModelBuildOptions{}); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("both layouts error = %v, want ErrInvalidArgument", err)
		}
	})
	t.Run("index referencing pytorch shard", func(t *testing.T) {
		dir := t.TempDir()
		writeCheckpointIndexFile(t, dir, map[string]string{"w": "weights.pt"})
		if _, _, _, err := BuildAndLoadDecoderOnlyModelFromDirectory(context.Background(), plan, dir, ModelBuildOptions{}); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("pt shard reference error = %v, want ErrInvalidArgument", err)
		}
	})
	t.Run("truncated payload", func(t *testing.T) {
		dir := t.TempDir()
		entries := hfEntries(t, true, false)
		defer closeEntries(entries)
		path := writeCheckpointShardFile(t, dir, ModelBundleWeightsFile, entries)
		info, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.Truncate(path, info.Size()-1); err != nil {
			t.Fatal(err)
		}
		_, _, resolution, err := BuildAndLoadDecoderOnlyModelFromDirectory(context.Background(), plan, dir, ModelBuildOptions{})
		if !errors.Is(err, errs.ErrInvalidSerialization) {
			t.Fatalf("truncated error = %v, want ErrInvalidSerialization", err)
		}
		if resolution != nil {
			t.Fatalf("truncated resolution = %+v, want nil (resolution itself failed)", resolution)
		}
	})
}

func TestBuildAndLoadFromDirectoryBounds(t *testing.T) {
	plan := tinyLlamaPlan(t, nil)
	setupSingle := func(t *testing.T) string {
		t.Helper()
		dir := t.TempDir()
		entries := hfEntries(t, true, false)
		defer closeEntries(entries)
		writeCheckpointShardFile(t, dir, ModelBundleWeightsFile, entries)
		return dir
	}

	t.Run("materialized budget preflight", func(t *testing.T) {
		dir := setupSingle(t)
		// Fixture F32: byte sumber 5472 + byte konversi 5472 = 10944.
		opts := ModelBuildOptions{MaxMaterializedBytes: 10000}
		model, _, resolution, err := BuildAndLoadDecoderOnlyModelFromDirectory(context.Background(), plan, dir, opts)
		if model != nil {
			_ = model.Close()
			t.Fatal("over-budget build must not publish a model")
		}
		if !IsResourceLimit(err) {
			t.Fatalf("materialized budget error = %v, want ResourceLimitError", err)
		}
		if !strings.Contains(err.Error(), "checkpoint_materialized_bytes") {
			t.Fatalf("materialized budget error = %v, want checkpoint_materialized_bytes limit", err)
		}
		if resolution == nil || resolution.Layout != CheckpointLayoutSingleFile {
			t.Fatalf("over-budget resolution = %+v, want single-file resolution for diagnosis", resolution)
		}
	})

	t.Run("loader total bytes bound", func(t *testing.T) {
		dir := setupSingle(t)
		loadLimits := DefaultSafetensorsLoadLimits()
		loadLimits.MaxTotalBytes = 100
		// Materialized budget follows the load total when unset, so
		// disable the preflight blow-up differentiation by giving an
		// explicit generous materialized budget; the loader's own
		// total-bytes check must still reject the checkpoint.
		opts := ModelBuildOptions{LoadLimits: loadLimits, MaxMaterializedBytes: 1 << 30}
		model, _, _, err := BuildAndLoadDecoderOnlyModelFromDirectory(context.Background(), plan, dir, opts)
		if model != nil {
			_ = model.Close()
			t.Fatal("over-total build must not publish a model")
		}
		if !IsResourceLimit(err) {
			t.Fatalf("load total error = %v, want ResourceLimitError", err)
		}
	})

	t.Run("inconsistent file and load limits", func(t *testing.T) {
		dir := setupSingle(t)
		loadLimits := DefaultSafetensorsLoadLimits()
		loadLimits.MaxShardFileBytes = 1024
		opts := ModelBuildOptions{LoadLimits: loadLimits}
		if _, _, _, err := BuildAndLoadDecoderOnlyModelFromDirectory(context.Background(), plan, dir, opts); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("inconsistent limits error = %v, want ErrInvalidArgument", err)
		}
	})

	t.Run("cancelled context", func(t *testing.T) {
		dir := setupSingle(t)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		if _, _, _, err := BuildAndLoadDecoderOnlyModelFromDirectory(ctx, plan, dir, ModelBuildOptions{}); !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled error = %v, want context.Canceled", err)
		}
	})
}
