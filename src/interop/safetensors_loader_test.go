package interop

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

const shardedIndexJSON = `{
  "metadata": {"total_size": 32},
  "weight_map": {
    "layer.0.bias": "model-00001-of-00002.safetensors",
    "layer.0.weight": "model-00001-of-00002.safetensors",
    "layer.1.weight": "model-00002-of-00002.safetensors"
  }
}`

func writeShardedTestWeights(t *testing.T, dir string, indexJSON string) *SafetensorsIndex {
	t.Helper()
	limits := DefaultSafetensorsLimits()
	bias := mustTensor(t, []float32{0.25, 0.5}, 2)
	defer bias.Close()
	first := mustTensor(t, []float32{1, 2, 3, 4}, 2, 2)
	defer first.Close()
	second := mustTensor(t, []float32{5, 6}, 2)
	defer second.Close()

	if err := WriteSafetensorsFile(filepath.Join(dir, "model-00001-of-00002.safetensors"),
		[]SafetensorsWriteEntry{{Name: "layer.0.bias", Tensor: bias}, {Name: "layer.0.weight", Tensor: first}}, nil, limits); err != nil {
		t.Fatalf("write shard 1: %v", err)
	}
	if err := WriteSafetensorsFile(filepath.Join(dir, "model-00002-of-00002.safetensors"),
		[]SafetensorsWriteEntry{{Name: "layer.1.weight", Tensor: second}}, nil, limits); err != nil {
		t.Fatalf("write shard 2: %v", err)
	}
	index, err := ParseSafetensorsIndex([]byte(indexJSON), DefaultSafetensorsIndexLimits())
	if err != nil {
		t.Fatalf("ParseSafetensorsIndex: %v", err)
	}
	return index
}

func readStateFloat32(t *testing.T, state *nn.StateDict, name string) []float32 {
	t.Helper()
	value, err := state.Get(name)
	if err != nil {
		t.Fatalf("state.Get(%q): %v", name, err)
	}
	defer value.Close()
	got, err := tensor.Read[float32](value)
	if err != nil {
		t.Fatalf("tensor.Read(%q): %v", name, err)
	}
	return got
}

func assertFloat32Equal(t *testing.T, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("length = %d, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("value[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestLoadSafetensorsWeightsAll(t *testing.T) {
	dir := t.TempDir()
	index := writeShardedTestWeights(t, dir, shardedIndexJSON)
	state, diagnostics, err := LoadSafetensorsWeights(context.Background(), dir, index, SafetensorsLoadOptions{}, DefaultSafetensorsLoadLimits())
	if err != nil {
		t.Fatalf("LoadSafetensorsWeights: %v", err)
	}
	defer state.Close()
	if !diagnostics.Empty() {
		t.Fatalf("diagnostics = %+v", diagnostics)
	}
	want := []string{"layer.0.bias", "layer.0.weight", "layer.1.weight"}
	got := state.Names()
	if len(got) != len(want) {
		t.Fatalf("Names = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("Names = %v, want %v", got, want)
		}
	}
	assertFloat32Equal(t, readStateFloat32(t, state, "layer.0.bias"), []float32{0.25, 0.5})
	assertFloat32Equal(t, readStateFloat32(t, state, "layer.0.weight"), []float32{1, 2, 3, 4})
	assertFloat32Equal(t, readStateFloat32(t, state, "layer.1.weight"), []float32{5, 6})
}

func TestLoadSafetensorsWeightsDiagnostics(t *testing.T) {
	dir := t.TempDir()
	index := writeShardedTestWeights(t, dir, shardedIndexJSON)
	options := SafetensorsLoadOptions{Expected: []string{"layer.0.weight", "absent.weight", "layer.0.weight"}}
	state, diagnostics, err := LoadSafetensorsWeights(context.Background(), dir, index, options, DefaultSafetensorsLoadLimits())
	if err != nil {
		t.Fatalf("LoadSafetensorsWeights: %v", err)
	}
	defer state.Close()
	if len(diagnostics.Missing) != 1 || diagnostics.Missing[0] != "absent.weight" {
		t.Fatalf("Missing = %v", diagnostics.Missing)
	}
	if len(diagnostics.Unexpected) != 2 || diagnostics.Unexpected[0] != "layer.0.bias" || diagnostics.Unexpected[1] != "layer.1.weight" {
		t.Fatalf("Unexpected = %v", diagnostics.Unexpected)
	}
	if len(diagnostics.Duplicates) != 1 || diagnostics.Duplicates[0] != "layer.0.weight" {
		t.Fatalf("Duplicates = %v", diagnostics.Duplicates)
	}
	names := state.Names()
	if len(names) != 1 || names[0] != "layer.0.weight" {
		t.Fatalf("Names = %v", names)
	}

	options.Strict = true
	strictState, strictDiagnostics, err := LoadSafetensorsWeights(context.Background(), dir, index, options, DefaultSafetensorsLoadLimits())
	if strictState != nil {
		strictState.Close()
		t.Fatal("strict mode should not return a state")
	}
	var keyErr *WeightKeyError
	if !errors.As(err, &keyErr) || !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("strict error = %v", err)
	}
	if len(strictDiagnostics.Missing) != 1 || !strings.Contains(keyErr.Error(), "missing=1") {
		t.Fatalf("strict diagnostics = %+v, error = %v", strictDiagnostics, keyErr)
	}
}

func TestLoadSafetensorsWeightsMapping(t *testing.T) {
	dir := t.TempDir()
	index := writeShardedTestWeights(t, dir, shardedIndexJSON)
	mapper := SafetensorsWeightMapFunc(func(source string) (string, bool) {
		switch source {
		case "layer.0.bias", "layer.0.weight":
			return "duplicate", true
		case "layer.1.weight":
			return "", false
		default:
			return source, true
		}
	})
	state, diagnostics, err := LoadSafetensorsWeights(context.Background(), dir, index, SafetensorsLoadOptions{Mapper: mapper}, DefaultSafetensorsLoadLimits())
	if err != nil {
		t.Fatalf("LoadSafetensorsWeights: %v", err)
	}
	defer state.Close()
	if len(diagnostics.Unmapped) != 1 || diagnostics.Unmapped[0] != "layer.1.weight" {
		t.Fatalf("Unmapped = %v", diagnostics.Unmapped)
	}
	if len(diagnostics.DuplicateTargets) != 1 || diagnostics.DuplicateTargets[0] != "duplicate" {
		t.Fatalf("DuplicateTargets = %v", diagnostics.DuplicateTargets)
	}
	names := state.Names()
	if len(names) != 1 || names[0] != "duplicate" {
		t.Fatalf("Names = %v", names)
	}
	assertFloat32Equal(t, readStateFloat32(t, state, "duplicate"), []float32{0.25, 0.5})
}

func TestLoadSafetensorsWeightsRejectsBadInput(t *testing.T) {
	dir := t.TempDir()
	index := writeShardedTestWeights(t, dir, shardedIndexJSON)
	cases := []struct {
		name     string
		dir      string
		index    *SafetensorsIndex
		ctx      context.Context
		options  SafetensorsLoadOptions
		limits   SafetensorsLoadLimits
		want     error
		resource bool
	}{
		{"nil context", dir, index, nil, SafetensorsLoadOptions{}, DefaultSafetensorsLoadLimits(), errs.ErrInvalidArgument, false},
		{"nil index", dir, nil, context.Background(), SafetensorsLoadOptions{}, DefaultSafetensorsLoadLimits(), errs.ErrInvalidArgument, false},
		{"bad limits", dir, index, context.Background(), SafetensorsLoadOptions{}, SafetensorsLoadLimits{}, errs.ErrInvalidArgument, false},
		{"dtype mismatch", dir, index, context.Background(), SafetensorsLoadOptions{ExpectedDType: dtype.Float64}, DefaultSafetensorsLoadLimits(), errs.ErrUnsupportedDType, false},
		{"bad expected name", dir, index, context.Background(), SafetensorsLoadOptions{Expected: []string{"bad..name"}}, DefaultSafetensorsLoadLimits(), errs.ErrInvalidArgument, false},
		{"bad target name", dir, index, context.Background(), SafetensorsLoadOptions{Mapper: SafetensorsWeightMapFunc(func(string) (string, bool) { return ".bad", true })}, DefaultSafetensorsLoadLimits(), errs.ErrInvalidArgument, false},
		{"missing tensor", dir, func() *SafetensorsIndex {
			broken, err := ParseSafetensorsIndex([]byte(strings.Replace(shardedIndexJSON, `"layer.1.weight"`, `"ghost.weight"`, 1)), DefaultSafetensorsIndexLimits())
			if err != nil {
				t.Fatalf("parse broken index: %v", err)
			}
			return broken
		}(), context.Background(), SafetensorsLoadOptions{}, DefaultSafetensorsLoadLimits(), errs.ErrInvalidSerialization, false},
		{"missing shard", dir, func() *SafetensorsIndex {
			broken, err := ParseSafetensorsIndex([]byte(strings.Replace(shardedIndexJSON, "model-00002-of-00002.safetensors", "missing-shard.safetensors", 1)), DefaultSafetensorsIndexLimits())
			if err != nil {
				t.Fatalf("parse broken index: %v", err)
			}
			return broken
		}(), context.Background(), SafetensorsLoadOptions{}, DefaultSafetensorsLoadLimits(), os.ErrNotExist, false},
		{"total bytes", dir, index, context.Background(), SafetensorsLoadOptions{}, func() SafetensorsLoadLimits { l := DefaultSafetensorsLoadLimits(); l.MaxTotalBytes = 10; return l }(), nil, true},
		{"shard bytes", dir, index, context.Background(), SafetensorsLoadOptions{}, func() SafetensorsLoadLimits {
			l := DefaultSafetensorsLoadLimits()
			l.MaxShardFileBytes = 10
			l.MaxHeaderBytes = 4
			return l
		}(), nil, true},
		{"tensor count", dir, index, context.Background(), SafetensorsLoadOptions{}, func() SafetensorsLoadLimits { l := DefaultSafetensorsLoadLimits(); l.MaxTensors = 1; return l }(), nil, true},
		{"elements", dir, index, context.Background(), SafetensorsLoadOptions{}, func() SafetensorsLoadLimits { l := DefaultSafetensorsLoadLimits(); l.MaxElements = 1; return l }(), nil, true},
		{"canceled", dir, index, func() context.Context { ctx, cancel := context.WithCancel(context.Background()); cancel(); return ctx }(), SafetensorsLoadOptions{}, DefaultSafetensorsLoadLimits(), context.Canceled, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			state, _, err := LoadSafetensorsWeights(tc.ctx, tc.dir, tc.index, tc.options, tc.limits)
			if state != nil {
				state.Close()
				t.Fatal("failed load should not return a state")
			}
			if err == nil {
				t.Fatal("expected error")
			}
			if tc.resource {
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

func TestLoadSafetensorsWeightsStrictWithoutDiagnostics(t *testing.T) {
	dir := t.TempDir()
	index := writeShardedTestWeights(t, dir, shardedIndexJSON)
	state, diagnostics, err := LoadSafetensorsWeights(context.Background(), dir, index, SafetensorsLoadOptions{Strict: true}, DefaultSafetensorsLoadLimits())
	if err != nil {
		t.Fatalf("LoadSafetensorsWeights: %v", err)
	}
	defer state.Close()
	if !diagnostics.Empty() {
		t.Fatalf("diagnostics = %+v", diagnostics)
	}
	info, err := os.Stat(filepath.Join(dir, "model-00001-of-00002.safetensors"))
	if err != nil || info.Size() == 0 {
		t.Fatalf("shard stat: %v", err)
	}
}
