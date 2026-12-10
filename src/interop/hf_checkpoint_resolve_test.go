package interop

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func writeCheckpointShardFile(t *testing.T, dir, name string, entries []SafetensorsWriteEntry) string {
	t.Helper()
	path := filepath.Join(dir, name)
	if err := WriteSafetensorsFile(path, entries, nil, DefaultSafetensorsLimits()); err != nil {
		t.Fatalf("write checkpoint shard %s: %v", name, err)
	}
	return path
}

func TestResolveCheckpointIndexSingleFile(t *testing.T) {
	dir := t.TempDir()
	entries := hfEntries(t, true, false)
	defer closeEntries(entries)
	path := writeCheckpointShardFile(t, dir, ModelBundleWeightsFile, entries)
	if err := os.WriteFile(filepath.Join(dir, ModelBundleConfigFile), []byte("{}"), 0o600); err != nil {
		t.Fatal(err)
	}
	resolution, err := ResolveCheckpointIndex(dir, DefaultSafetensorsIndexLimits(), DefaultSafetensorsLimits())
	if err != nil {
		t.Fatalf("ResolveCheckpointIndex single: %v", err)
	}
	if resolution.Layout != CheckpointLayoutSingleFile || len(resolution.Shards) != 1 ||
		resolution.Shards[0].Name != ModelBundleWeightsFile || resolution.Shards[0].TensorCount != 21 {
		t.Fatalf("single resolution = %+v", resolution)
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if resolution.TotalSizeBytes != info.Size() || resolution.Index.TotalSize != 5472 || !resolution.Index.HasTotalSize {
		t.Fatalf("single totals = file %d index %d/%v, want %d and 5472", resolution.TotalSizeBytes, resolution.Index.TotalSize, resolution.Index.HasTotalSize, info.Size())
	}
	wantNames := make([]string, 0, len(entries))
	for _, entry := range entries {
		wantNames = append(wantNames, entry.Name)
	}
	sort.Strings(wantNames)
	if strings.Join(resolution.WeightNames(), ",") != strings.Join(wantNames, ",") {
		t.Fatalf("single weight names = %v, want %v", resolution.WeightNames(), wantNames)
	}

	manifest, err := resolution.CanonicalTensorManifest(
		"example/model:rev1",
		&ArtifactArchitectureRef{ModelType: "llama", Class: "LlamaForCausalLM"},
		nil,
		[]string{ModelBundleConfigFile},
	)
	if err != nil {
		t.Fatalf("CanonicalTensorManifest single: %v", err)
	}
	if len(manifest.Files) != 2 || len(manifest.Tensors) != 21 || manifest.Tensors[0].Name != "lm_head.weight" {
		t.Fatalf("canonical single manifest = %+v", manifest)
	}
	for _, tensor := range manifest.Tensors {
		if tensor.ByteOffset < 0 || tensor.ByteOffset+tensor.ByteSize > info.Size() {
			t.Fatalf("canonical tensor %q range [%d,+%d] escapes file size %d", tensor.Name, tensor.ByteOffset, tensor.ByteSize, info.Size())
		}
	}
}

func TestResolveCheckpointIndexShardedAndAmbiguousLayouts(t *testing.T) {
	dir := t.TempDir()
	entries := hfEntries(t, true, false)
	defer closeEntries(entries)
	half := len(entries) / 2
	shardNames := []string{"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}
	weightMap := map[string]string{}
	for i, shard := range shardNames {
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
	indexJSON, err := json.Marshal(map[string]any{"weight_map": weightMap})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, SafetensorsIndexFileName), indexJSON, 0o600); err != nil {
		t.Fatal(err)
	}
	resolution, err := ResolveCheckpointIndex(dir, DefaultSafetensorsIndexLimits(), DefaultSafetensorsLimits())
	if err != nil {
		t.Fatalf("ResolveCheckpointIndex sharded: %v", err)
	}
	if resolution.Layout != CheckpointLayoutSharded || resolution.IndexFile != SafetensorsIndexFileName ||
		len(resolution.Shards) != 2 || resolution.Shards[0].TensorCount != half || resolution.Shards[1].TensorCount != len(entries)-half {
		t.Fatalf("sharded resolution = %+v", resolution)
	}
	var wantTotal int64
	for _, shard := range resolution.Shards {
		wantTotal += shard.SizeBytes
	}
	if resolution.TotalSizeBytes != wantTotal {
		t.Fatalf("sharded total = %d, want %d", resolution.TotalSizeBytes, wantTotal)
	}
	shardedManifest, err := resolution.CanonicalTensorManifest("example/model:rev1", nil, nil, nil)
	if err != nil {
		t.Fatalf("CanonicalTensorManifest sharded: %v", err)
	}
	if len(shardedManifest.Tensors) != len(entries) || len(shardedManifest.Files) != 2 {
		t.Fatalf("canonical sharded manifest tensors/files = %d/%d, want %d/2", len(shardedManifest.Tensors), len(shardedManifest.Files), len(entries))
	}
	shardSizes := map[string]int64{}
	for _, shard := range resolution.Shards {
		shardSizes[shard.Name] = shard.SizeBytes
	}
	for _, tensor := range shardedManifest.Tensors {
		size, ok := shardSizes[tensor.File]
		if !ok {
			t.Fatalf("canonical tensor %q references undeclared shard %q", tensor.Name, tensor.File)
		}
		if tensor.ByteOffset < 0 || tensor.ByteOffset+tensor.ByteSize > size {
			t.Fatalf("canonical tensor %q range escapes shard %q size %d", tensor.Name, tensor.File, size)
		}
	}

	if err := os.WriteFile(filepath.Join(dir, ModelBundleWeightsFile), []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := ResolveCheckpointIndex(dir, DefaultSafetensorsIndexLimits(), DefaultSafetensorsLimits()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("both layouts error = %v, want ErrInvalidArgument", err)
	}
}

func TestResolveCheckpointIndexMissingAndDuplicates(t *testing.T) {
	if _, err := ResolveCheckpointIndex(t.TempDir(), DefaultSafetensorsIndexLimits(), DefaultSafetensorsLimits()); !errors.Is(err, errs.ErrMissingWeights) {
		t.Fatalf("empty directory error = %v, want ErrMissingWeights", err)
	}

	dir := t.TempDir()
	dup1 := SafetensorsWriteEntry{Name: "dup.weight", Tensor: seqF32Tensor(t, []int64{2}, 0)}
	only1 := SafetensorsWriteEntry{Name: "only1.weight", Tensor: seqF32Tensor(t, []int64{2}, 10)}
	dup2 := SafetensorsWriteEntry{Name: "dup.weight", Tensor: seqF32Tensor(t, []int64{2}, 20)}
	only2 := SafetensorsWriteEntry{Name: "only2.weight", Tensor: seqF32Tensor(t, []int64{2}, 30)}
	defer closeEntries([]SafetensorsWriteEntry{dup1, only1, dup2, only2})
	writeCheckpointShardFile(t, dir, "model-00001-of-00002.safetensors", []SafetensorsWriteEntry{dup1, only1})
	writeCheckpointShardFile(t, dir, "model-00002-of-00002.safetensors", []SafetensorsWriteEntry{dup2, only2})
	indexJSON, err := json.Marshal(map[string]any{"weight_map": map[string]string{
		"dup.weight":     "model-00001-of-00002.safetensors",
		"only1.weight":   "model-00001-of-00002.safetensors",
		"only2.weight":   "model-00002-of-00002.safetensors",
		"missing.weight": "model-00002-of-00002.safetensors",
	}})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, SafetensorsIndexFileName), indexJSON, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := ResolveCheckpointIndex(dir, DefaultSafetensorsIndexLimits(), DefaultSafetensorsLimits()); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("duplicate/missing shard tensor error = %v, want ErrInvalidSerialization", err)
	}
}

func TestResolveCheckpointIndexCanonicalManifestDuplicateFile(t *testing.T) {
	dir := t.TempDir()
	entries := hfEntries(t, true, false)
	defer closeEntries(entries)
	writeCheckpointShardFile(t, dir, ModelBundleWeightsFile, entries)
	resolution, err := ResolveCheckpointIndex(dir, DefaultSafetensorsIndexLimits(), DefaultSafetensorsLimits())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := resolution.CanonicalTensorManifest("example/model:rev1", nil, nil, []string{ModelBundleWeightsFile}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("duplicate canonical file error = %v, want ErrInvalidArgument", err)
	}
	if _, err := resolution.CanonicalTensorManifest("example/model:rev1", nil, nil, []string{"missing.json"}); err == nil {
		t.Fatal("missing canonical config file must fail")
	}
}
