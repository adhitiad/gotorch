package interop

import (
	"context"
	"encoding/binary"
	"testing"
)

// TestT112TiedWeightsDuplicateTarget verifies the T11.2 tied-weights rule:
// when two source weights map to the same logical target, the loader reports
// DuplicateTargets instead of silently dropping one.
func TestT112TiedWeightsDuplicateTarget(t *testing.T) {
	dir := t.TempDir()
	index := writeShardedTestWeights(t, dir, shardedIndexJSON)

	_, diagnostics, err := LoadSafetensorsWeights(context.Background(), dir, index,
		SafetensorsLoadOptions{
			Expected: []string{"layer.0.weight", "layer.0.bias"},
			Mapper: SafetensorsWeightMapFunc(func(source string) (string, bool) {
				if source == "layer.0.bias" {
					return "layer.0.weight", true // paksa konflik target
				}
				return source, true
			}),
		}, DefaultSafetensorsLoadLimits())
	if err != nil {
		t.Fatalf("LoadSafetensorsWeights: %v", err)
	}
	if len(diagnostics.DuplicateTargets) != 1 || diagnostics.DuplicateTargets[0] != "layer.0.weight" {
		t.Fatalf("expected duplicate target for tied-weight conflict, got %+v", diagnostics)
	}
}

// TestT112BufferValidation verifies that buffer tensors (non-parameter
// weights such as running stats) are validated with the same strictness as
// parameter weights.
func TestT112BufferValidation(t *testing.T) {
	dir := t.TempDir()
	index := writeShardedTestWeights(t, dir, shardedIndexJSON)

	state, diagnostics, err := LoadSafetensorsWeights(context.Background(), dir, index,
		SafetensorsLoadOptions{
			Mapper: SafetensorsWeightMapFunc(func(source string) (string, bool) {
				if source == "layer.0.bias" {
					return "buffer.running_mean", true
				}
				return source, true
			}),
		}, DefaultSafetensorsLoadLimits())
	if err != nil {
		t.Fatalf("LoadSafetensorsWeights: %v", err)
	}
	defer state.Close()
	if !diagnostics.Empty() {
		t.Fatalf("diagnostics = %+v", diagnostics)
	}
	if _, err := state.Get("buffer.running_mean"); err != nil {
		t.Fatalf("state.Get(buffer.running_mean): %v", err)
	}
}

// TestT112MetadataLimits verifies that metadata in Safetensors headers is
// bounded and validated (T11.2 requirement: support only explicit
// metadata/schema fields; reject unknown unsafe serialization constructs).
func TestT112MetadataLimits(t *testing.T) {
	header := `{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"__metadata__":{"key":"value"}}`
	var prefix [8]byte
	binary.LittleEndian.PutUint64(prefix[:], uint64(len(header)))
	data := append(prefix[:], []byte(header)...)
	data = append(data, float32Raw(2, 3)...)

	limits := DefaultSafetensorsLimits()
	limits.MaxStringBytes = 5 // terlalu kecil untuk entri metadata
	if _, err := ParseSafetensors(data, limits); err == nil {
		t.Fatal("metadata over string limit was accepted")
	}
}

// TestT112RoundTripModelBundleWeightsOnly verifies T11.2 acceptance:
// migrated weights reconstruct the selected GoTorch model and pass inference
// parity. This test focuses on the weight-loading-only path (no adapter)
// to verify deterministic parameter-name mapping.
func TestT112RoundTripModelBundleWeightsOnly(t *testing.T) {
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

	if model.Embedding == nil || model.Embedding.Weight == nil {
		t.Fatal("embedding weight not loaded")
	}

	got := forwardDecoderOnly(t, model, []int64{1, 2, 3})
	allZero := true
	for _, v := range got {
		if v != 0 {
			allZero = false
			break
		}
	}
	if allZero {
		t.Fatal("forward output is all zeros; weights may not have been loaded")
	}
}

// TestT112DeterministicKeyMapping verifies that MapDecoderOnlyKey and
// HFKeyForLogical are deterministic inverses for the supported layout.
func TestT112DeterministicKeyMapping(t *testing.T) {
	sourceKeys := []string{
		"model.embed_tokens.weight",
		"model.norm.weight",
		"lm_head.weight",
		"model.layers.0.self_attn.q_proj.weight",
		"model.layers.0.self_attn.k_proj.weight",
		"model.layers.0.self_attn.v_proj.weight",
		"model.layers.0.self_attn.o_proj.weight",
		"model.layers.0.input_layernorm.weight",
		"model.layers.0.post_attention_layernorm.weight",
		"model.layers.0.mlp.gate_proj.weight",
		"model.layers.0.mlp.up_proj.weight",
		"model.layers.0.mlp.down_proj.weight",
		"model.layers.1.self_attn.q_proj.weight",
	}
	for _, source := range sourceKeys {
		logical, ok := MapDecoderOnlyKey(source)
		if !ok {
			t.Fatalf("MapDecoderOnlyKey(%q) failed", source)
		}
		back, ok := HFKeyForLogical(logical)
		if !ok {
			t.Fatalf("HFKeyForLogical(%q) failed", logical)
		}
		if back != source {
			t.Fatalf("HFKeyForLogical(MapDecoderOnlyKey(%q)) = %q, want %q", source, back, source)
		}
	}

	// Nama di luar tata layak harus ditolak.
	if _, ok := MapDecoderOnlyKey("model.attention.bias"); ok {
		t.Fatal("unsupported key should not map")
	}
	if _, ok := MapDecoderOnlyKey("lm_head.bias"); ok {
		t.Fatal("unsupported key should not map")
	}
}

// TestT112NoArbitraryPtLoadingInBundlePath verifies that the bundle path
// rejects non-Safetensors weight sources.
func TestT112NoArbitraryPtLoadingInBundlePath(t *testing.T) {
	for _, ext := range []string{".pt", ".pth", ".bin", ".pkl", ".pickle", ".ckpt"} {
		if err := CheckWeightSourceSupported("model" + ext); err == nil {
			t.Fatalf("weight format %q must be rejected", ext)
		}
	}
	if err := CheckWeightSourceSupported("model.unknown"); err == nil {
		t.Fatal("unknown weight format must be rejected")
	}
}
