package interop

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

const validSafetensorsIndexJSON = `{
  "metadata": {"total_size": 32},
  "weight_map": {
    "layer.0.weight": "model-00001-of-00002.safetensors",
    "layer.1.weight": "model-00002-of-00002.safetensors"
  }
}`

func TestParseSafetensorsIndex(t *testing.T) {
	index, err := ParseSafetensorsIndex([]byte(validSafetensorsIndexJSON), DefaultSafetensorsIndexLimits())
	if err != nil {
		t.Fatalf("ParseSafetensorsIndex: %v", err)
	}
	if !index.HasTotalSize || index.TotalSize != 32 {
		t.Fatalf("total_size = %d (has=%v), want 32", index.TotalSize, index.HasTotalSize)
	}
	names := index.WeightNames()
	if len(names) != 2 || names[0] != "layer.0.weight" || names[1] != "layer.1.weight" {
		t.Fatalf("WeightNames = %v", names)
	}
	shards := index.ShardFiles()
	if len(shards) != 2 || shards[0] != "model-00001-of-00002.safetensors" || shards[1] != "model-00002-of-00002.safetensors" {
		t.Fatalf("ShardFiles = %v", shards)
	}
	shard, ok := index.ShardFor("layer.1.weight")
	if !ok || shard != "model-00002-of-00002.safetensors" {
		t.Fatalf("ShardFor = %q, %v", shard, ok)
	}
	if _, ok := index.ShardFor("absent"); ok {
		t.Fatal("absent weight should not resolve")
	}

	clone := index.Clone()
	clone.weightMap["layer.0.weight"] = "mutated.safetensors"
	clone.shards[0] = "mutated.safetensors"
	if index.weightMap["layer.0.weight"] != "model-00001-of-00002.safetensors" || index.shards[0] != "model-00001-of-00002.safetensors" {
		t.Fatal("Clone did not isolate index data")
	}
	if (*SafetensorsIndex)(nil).Clone() != nil || (*SafetensorsIndex)(nil).WeightNames() != nil {
		t.Fatal("nil index accessors should return nil")
	}
	if _, ok := (*SafetensorsIndex)(nil).ShardFor("x"); ok {
		t.Fatal("nil index should not resolve weights")
	}
}

func TestParseSafetensorsIndexRejectsMalformedInput(t *testing.T) {
	cases := []struct {
		name    string
		content string
		want    error
		limit   bool
	}{
		{"unknown field", strings.Replace(validSafetensorsIndexJSON, `"metadata":`, `"extra": 1, "metadata":`, 1), errs.ErrUnsupportedOperation, false},
		{"duplicate field", strings.Replace(validSafetensorsIndexJSON, `"metadata":`, `"metadata": {"total_size": 1}, "metadata":`, 1), errs.ErrInvalidSerialization, false},
		{"duplicate weight", strings.Replace(validSafetensorsIndexJSON, `"layer.1.weight":`, `"layer.0.weight": "model-00001-of-00002.safetensors", "layer.1.weight":`, 1), errs.ErrInvalidSerialization, false},
		{"trailing JSON", validSafetensorsIndexJSON + ` {}`, errs.ErrInvalidSerialization, false},
		{"truncated", `{"metadata": {}`, errs.ErrInvalidSerialization, false},
		{"unknown metadata field", strings.Replace(validSafetensorsIndexJSON, `"total_size": 32`, `"total_size": 32, "format": "pt"`, 1), errs.ErrUnsupportedOperation, false},
		{"negative total", strings.Replace(validSafetensorsIndexJSON, `"total_size": 32`, `"total_size": -1`, 1), errs.ErrInvalidArgument, false},
		{"fractional total", strings.Replace(validSafetensorsIndexJSON, `"total_size": 32`, `"total_size": 1.5`, 1), errs.ErrInvalidSerialization, false},
		{"non-string shard", strings.Replace(validSafetensorsIndexJSON, `"model-00001-of-00002.safetensors"`, `7`, 1), errs.ErrInvalidSerialization, false},
		{"shard traversal", strings.Replace(validSafetensorsIndexJSON, `"model-00001-of-00002.safetensors"`, `"../model-00001-of-00002.safetensors"`, 1), errs.ErrInvalidArgument, false},
		{"shard absolute", strings.Replace(validSafetensorsIndexJSON, `"model-00001-of-00002.safetensors"`, `"/model.safetensors"`, 1), errs.ErrInvalidArgument, false},
		{"shard suffix", strings.Replace(validSafetensorsIndexJSON, `"model-00001-of-00002.safetensors"`, `"model-00001-of-00002.bin"`, 1), errs.ErrInvalidArgument, false},
		{"shard separator", strings.Replace(validSafetensorsIndexJSON, `"model-00001-of-00002.safetensors"`, `"sub/model.safetensors"`, 1), errs.ErrInvalidArgument, false},
		{"shard control", strings.Replace(validSafetensorsIndexJSON, `"model-00001-of-00002.safetensors"`, `"model\u0000.safetensors"`, 1), errs.ErrInvalidSerialization, false},
		{"weight name dots", strings.Replace(validSafetensorsIndexJSON, `"layer.0.weight"`, `"layer..0.weight"`, 1), errs.ErrInvalidArgument, false},
		{"weight name leading dot", strings.Replace(validSafetensorsIndexJSON, `"layer.0.weight"`, `".layer.0.weight"`, 1), errs.ErrInvalidArgument, false},
		{"nested shard object", strings.Replace(validSafetensorsIndexJSON, `"model-00001-of-00002.safetensors"`, `{"name": "x"}`, 1), errs.ErrInvalidSerialization, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseSafetensorsIndex([]byte(tc.content), DefaultSafetensorsIndexLimits())
			if err == nil {
				t.Fatal("expected error")
			}
			if tc.limit {
				if !IsResourceLimit(err) {
					t.Fatalf("expected ResourceLimitError, got %v", err)
				}
				return
			}
			if !errors.Is(err, tc.want) {
				t.Fatalf("error = %v, want %v", err, tc.want)
			}
		})
	}
}

func TestParseSafetensorsIndexResourceLimits(t *testing.T) {
	cases := []struct {
		name    string
		limits  SafetensorsIndexLimits
		content string
	}{
		{"file bytes", func() SafetensorsIndexLimits { l := DefaultSafetensorsIndexLimits(); l.MaxFileBytes = 10; return l }(), validSafetensorsIndexJSON},
		{"object fields", func() SafetensorsIndexLimits { l := DefaultSafetensorsIndexLimits(); l.MaxObjectFields = 1; return l }(), validSafetensorsIndexJSON},
		{"entries", func() SafetensorsIndexLimits { l := DefaultSafetensorsIndexLimits(); l.MaxEntries = 1; return l }(), validSafetensorsIndexJSON},
		{"string bytes", func() SafetensorsIndexLimits { l := DefaultSafetensorsIndexLimits(); l.MaxStringBytes = 4; return l }(), validSafetensorsIndexJSON},
		{"shard files", func() SafetensorsIndexLimits { l := DefaultSafetensorsIndexLimits(); l.MaxShardFiles = 1; return l }(), validSafetensorsIndexJSON},
		{"invalid depth", func() SafetensorsIndexLimits { l := DefaultSafetensorsIndexLimits(); l.MaxDepth = 1; return l }(), validSafetensorsIndexJSON},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseSafetensorsIndex([]byte(tc.content), tc.limits)
			if !IsResourceLimit(err) && !errors.Is(err, errs.ErrInvalidArgument) {
				t.Fatalf("expected limit or invalid argument, got %v", err)
			}
		})
	}
}

func TestReadSafetensorsIndexFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), SafetensorsIndexFileName)
	if err := os.WriteFile(path, []byte(validSafetensorsIndexJSON), 0o644); err != nil {
		t.Fatalf("write index: %v", err)
	}
	index, err := ReadSafetensorsIndexFile(path, DefaultSafetensorsIndexLimits())
	if err != nil {
		t.Fatalf("ReadSafetensorsIndexFile: %v", err)
	}
	if len(index.WeightNames()) != 2 {
		t.Fatalf("WeightNames = %v", index.WeightNames())
	}

	limits := DefaultSafetensorsIndexLimits()
	limits.MaxFileBytes = 10
	if _, err := ReadSafetensorsIndexFile(path, limits); !IsResourceLimit(err) {
		t.Fatalf("expected ResourceLimitError, got %v", err)
	}
	if _, err := ReadSafetensorsIndexFile(filepath.Join(t.TempDir(), "missing.json"), DefaultSafetensorsIndexLimits()); err == nil {
		t.Fatal("missing index should fail")
	}
}

func TestSafetensorsIndexVersion(t *testing.T) {
	if SafetensorsIndexVersion != 1 {
		t.Fatalf("SafetensorsIndexVersion = %d, want 1", SafetensorsIndexVersion)
	}
	if SafetensorsIndexFileName != "safetensors.index.json" {
		t.Fatalf("SafetensorsIndexFileName = %q", SafetensorsIndexFileName)
	}
}
