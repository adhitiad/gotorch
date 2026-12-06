package interop

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

func tinyLlamaPlan(t *testing.T, tie *bool) *HuggingFacePlan {
	t.Helper()
	arch, err := ValidateHuggingFaceArchitecture("llama", "LlamaForCausalLM", dtype.Float32)
	if err != nil {
		t.Fatalf("ValidateHuggingFaceArchitecture: %v", err)
	}
	plan := &HuggingFacePlan{
		Architecture:          arch,
		DType:                 dtype.Float32,
		VocabularySize:        11,
		ModelDim:              8,
		HiddenDim:             16,
		QueryHeads:            2,
		KeyValueHeads:         1,
		HeadDim:               4,
		Layers:                2,
		MaxPositionEmbeddings: 16,
		RoPETheta:             10000,
	}
	if tie != nil {
		plan.TieWordEmbeddings = *tie
		plan.HasTieWordEmbeddings = true
	}
	return plan
}

func seqF32Tensor(t *testing.T, dims []int64, start float32) *tensor.Tensor {
	t.Helper()
	count := 1
	for _, d := range dims {
		count *= int(d)
	}
	values := make([]float32, count)
	for i := range values {
		values[i] = start + float32(i)*0.01
	}
	tt, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatalf("tensor.From: %v", err)
	}
	return tt
}

// hfEntries membangun entri bobot gaya checkpoint Llama kecil dengan nilai
// deterministik. Bila f16Emb, embedding ditulis sebagai float16.
func hfEntries(t *testing.T, withLMHead bool, f16Emb bool) []SafetensorsWriteEntry {
	t.Helper()
	var entries []SafetensorsWriteEntry
	add := func(name string, dims []int64, start float32) {
		entries = append(entries, SafetensorsWriteEntry{Name: name, Tensor: seqF32Tensor(t, dims, start)})
	}
	if f16Emb {
		bits := make([]tensor.Float16Bits, 11*8)
		for i := range bits {
			bits[i] = tensor.Float32ToFloat16Bits(float32(i) * 0.01)
		}
		emb, err := tensor.From(bits, int64(11), int64(8))
		if err != nil {
			t.Fatalf("f16 emb: %v", err)
		}
		entries = append(entries, SafetensorsWriteEntry{Name: "model.embed_tokens.weight", Tensor: emb})
	} else {
		add("model.embed_tokens.weight", []int64{11, 8}, 0)
	}
	add("model.norm.weight", []int64{8}, 5)
	if withLMHead {
		add("lm_head.weight", []int64{11, 8}, 2)
	}
	for layer := 0; layer < 2; layer++ {
		prefix := fmt.Sprintf("model.layers.%d.", layer)
		base := float32(10 + layer*10)
		add(prefix+"self_attn.q_proj.weight", []int64{8, 8}, base)
		add(prefix+"self_attn.k_proj.weight", []int64{4, 8}, base+1)
		add(prefix+"self_attn.v_proj.weight", []int64{4, 8}, base+2)
		add(prefix+"self_attn.o_proj.weight", []int64{8, 8}, base+3)
		add(prefix+"input_layernorm.weight", []int64{8}, base+4)
		add(prefix+"post_attention_layernorm.weight", []int64{8}, base+5)
		add(prefix+"mlp.gate_proj.weight", []int64{16, 8}, base+6)
		add(prefix+"mlp.up_proj.weight", []int64{16, 8}, base+7)
		add(prefix+"mlp.down_proj.weight", []int64{8, 16}, base+8)
	}
	return entries
}

func closeEntries(entries []SafetensorsWriteEntry) {
	for _, e := range entries {
		_ = e.Tensor.Close()
	}
}

func writeTwoShards(t *testing.T, dir string, entries []SafetensorsWriteEntry) *SafetensorsIndex {
	t.Helper()
	limits := DefaultSafetensorsLimits()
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
		if err := WriteSafetensorsFile(filepath.Join(dir, shard), part, nil, limits); err != nil {
			t.Fatalf("write shard %s: %v", shard, err)
		}
		for _, e := range part {
			weightMap[e.Name] = shard
		}
	}
	indexJSON, err := json.Marshal(map[string]any{"weight_map": weightMap})
	if err != nil {
		t.Fatal(err)
	}
	index, err := ParseSafetensorsIndex(indexJSON, DefaultSafetensorsIndexLimits())
	if err != nil {
		t.Fatalf("ParseSafetensorsIndex: %v", err)
	}
	return index
}

func forwardDecoderOnly(t *testing.T, model *transformer.DecoderOnlyModel, tokens []int64) []float32 {
	t.Helper()
	tape, err := nn.NewTape()
	if err != nil {
		t.Fatal(err)
	}
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	tokenTensor, err := tensor.From(tokens, int64(1), int64(len(tokens)))
	if err != nil {
		t.Fatal(err)
	}
	defer tokenTensor.Close()
	input, err := tape.NewVariable(tokenTensor, false)
	if err != nil {
		t.Fatal(err)
	}
	output, err := model.Forward(ctx, input, nil)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	value, err := output.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer value.Close()
	values, err := tensor.Read[float32](value)
	if err != nil {
		t.Fatal(err)
	}
	return values
}

func manualModelWithHFWeights(t *testing.T, plan *HuggingFacePlan, entries []SafetensorsWriteEntry, tied bool) *transformer.DecoderOnlyModel {
	t.Helper()
	desc, ok := transformer.LookupArchitecture("decoder-only", 0)
	if !ok {
		t.Fatal("decoder-only descriptor missing")
	}
	cfg := transformer.ModelConfig{
		VocabularySize: int64(plan.VocabularySize), HiddenDim: int64(plan.ModelDim),
		Layers: int64(plan.Layers), QueryHeads: int64(plan.QueryHeads), KeyValueHeads: int64(plan.KeyValueHeads),
		IntermediateDim: int64(plan.HiddenDim), MaxSeqLen: int64(plan.MaxPositionEmbeddings),
		RoPETheta: plan.RoPETheta, TieWeights: &tied, DType: dtype.Float32, RNG: nn.NewRNG(1),
	}
	model, err := transformer.NewDecoderOnlyModel("model", desc, cfg)
	if err != nil {
		t.Fatal(err)
	}
	nameMap := model.ParameterNameMap()
	state := nn.NewStateDict()
	defer state.Close()
	for _, e := range entries {
		logical, ok := MapDecoderOnlyKey(e.Name)
		if !ok {
			t.Fatalf("unmapped test key %q", e.Name)
		}
		actual := nameMap[logical]
		// Konversi f16 manual untuk jalur manual bila perlu.
		meta, err := e.Tensor.Metadata()
		if err != nil {
			t.Fatal(err)
		}
		tensorToPut := e.Tensor
		if meta.DType() == dtype.Float16 {
			converted, _, cerr := convertWeightTensor(e.Tensor, dtype.Float32)
			if cerr != nil {
				t.Fatal(cerr)
			}
			defer converted.Close()
			tensorToPut = converted
		}
		if err := state.Put(actual, tensorToPut); err != nil {
			t.Fatalf("Put %s: %v", actual, err)
		}
	}
	if err := nn.LoadStateDict(model, state); err != nil {
		t.Fatalf("LoadStateDict manual: %v", err)
	}
	return model
}

func TestBuildAndLoadDecoderOnlyUntiedParity(t *testing.T) {
	dir := t.TempDir()
	entries := hfEntries(t, true, false)
	defer closeEntries(entries)
	index := writeTwoShards(t, dir, entries)
	plan := tinyLlamaPlan(t, nil)
	model, report, err := BuildAndLoadDecoderOnlyModel(context.Background(), plan, dir, index, ModelBuildOptions{})
	if err != nil {
		t.Fatalf("BuildAndLoad: %v", err)
	}
	defer model.Close()
	if report.TiedWeights {
		t.Fatal("checkpoint with lm_head.weight must load untied by presence rule")
	}
	if report.LoadedKeys == 0 {
		t.Fatal("report LoadedKeys must be positive")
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
			t.Fatalf("parity mismatch at %d: got %v want %v", i, got[i], want[i])
		}
	}
}

func TestBuildAndLoadDecoderOnlyTied(t *testing.T) {
	dir := t.TempDir()
	entries := hfEntries(t, false, false)
	defer closeEntries(entries)
	index := writeTwoShards(t, dir, entries)
	plan := tinyLlamaPlan(t, nil)
	model, report, err := BuildAndLoadDecoderOnlyModel(context.Background(), plan, dir, index, ModelBuildOptions{})
	if err != nil {
		t.Fatalf("BuildAndLoad tied: %v", err)
	}
	defer model.Close()
	if !report.TiedWeights || model.Head == nil || !model.Head.Tied() {
		t.Fatalf("expected tied head by absence rule: report=%+v head=%v", report, model.Head)
	}
	if model.Head.WeightParameter() != model.Embedding.Weight {
		t.Fatal("tied head must share embedding parameter")
	}
	out := forwardDecoderOnly(t, model, []int64{3, 1})
	if len(out) != 2*11 {
		t.Fatalf("tied forward output length %d", len(out))
	}
}

func TestBuildAndLoadDecoderOnlyF16Conversion(t *testing.T) {
	dir := t.TempDir()
	entries := hfEntries(t, true, true)
	defer closeEntries(entries)
	index := writeTwoShards(t, dir, entries)
	plan := tinyLlamaPlan(t, nil)
	model, report, err := BuildAndLoadDecoderOnlyModel(context.Background(), plan, dir, index, ModelBuildOptions{})
	if err != nil {
		t.Fatalf("BuildAndLoad f16: %v", err)
	}
	defer model.Close()
	if report.SourceDTypes["float16"] != 1 {
		t.Fatalf("expected one float16 source tensor counted, report=%+v", report)
	}
	if report.ConvertedKeys < 1 {
		t.Fatalf("expected at least one converted key, report=%+v", report)
	}
	embValue := model.Embedding.Weight.Value()
	meta, err := embValue.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if meta.DType() != dtype.Float32 {
		t.Fatalf("embedding dtype after load = %v, want float32", meta.DType())
	}
	_ = embValue.Close()
}

func TestBuildAndLoadDecoderOnlyErrors(t *testing.T) {
	ctx := context.Background()
	plan := tinyLlamaPlan(t, nil)

	// Kunci hilang: buang satu entri dari shard dan indeks selaras (loader
	// ketat harus melaporkan missing terhadap expected yang diturunkan model).
	entries := hfEntries(t, true, false)
	trimmed := entries[:len(entries)-1]
	dir := t.TempDir()
	index := writeTwoShards(t, dir, trimmed)
	closeEntries(entries)
	if _, _, err := BuildAndLoadDecoderOnlyModel(ctx, plan, dir, index, ModelBuildOptions{}); err == nil {
		t.Fatal("missing weight must fail")
	} else {
		var keyErr *WeightKeyError
		if !errors.As(err, &keyErr) {
			t.Fatalf("missing weight error must be WeightKeyError, got %T: %v", err, err)
		}
		if len(keyErr.Diagnostics.Missing) == 0 {
			t.Fatal("WeightKeyError must list missing keys")
		}
	}

	// Kunci tak dikenal: entri ekstra di shard dan indeks.
	entries2 := hfEntries(t, true, false)
	defer closeEntries(entries2)
	entries2 = append(entries2, SafetensorsWriteEntry{Name: "model.extra.weight", Tensor: seqF32Tensor(t, []int64{2}, 0)})
	dir2 := t.TempDir()
	index2 := writeTwoShards(t, dir2, entries2)
	if _, _, err := BuildAndLoadDecoderOnlyModel(ctx, plan, dir2, index2, ModelBuildOptions{}); err == nil {
		t.Fatal("unexpected weight must fail in strict mode")
	}

	// Shape salah pada embedding.
	entries3 := hfEntries(t, true, false)
	defer closeEntries(entries3)
	entries3[0].Tensor.Close()
	entries3[0].Tensor = seqF32Tensor(t, []int64{11, 4}, 0)
	dir3 := t.TempDir()
	index3 := writeTwoShards(t, dir3, entries3)
	if _, _, err := BuildAndLoadDecoderOnlyModel(ctx, plan, dir3, index3, ModelBuildOptions{}); err == nil {
		t.Fatal("shape mismatch must fail loading")
	}

	// Tied eksplisit tetapi checkpoint memuat lm_head.weight.
	tieTrue := true
	entries4 := hfEntries(t, true, false)
	defer closeEntries(entries4)
	dir4 := t.TempDir()
	index4 := writeTwoShards(t, dir4, entries4)
	if _, _, err := BuildAndLoadDecoderOnlyModel(ctx, plan, dir4, index4, ModelBuildOptions{TieWeights: &tieTrue}); err == nil {
		t.Fatal("explicit tie with lm_head present must fail")
	}
}

func TestCheckWeightSourceSupported(t *testing.T) {
	if err := CheckWeightSourceSupported("model-00001-of-00002.safetensors"); err != nil {
		t.Fatalf("safetensors must be accepted: %v", err)
	}
	for _, name := range []string{"pytorch_model.bin", "model.pt", "weights.pkl", "checkpoint.ckpt", "weights"} {
		if err := CheckWeightSourceSupported(name); !errors.Is(err, errs.ErrUnsupportedOperation) {
			t.Fatalf("%s must be rejected as unsupported, got %v", name, err)
		}
	}
}

func TestManifestVocabularyDigestValidation(t *testing.T) {
	artifact := ManifestTokenizerArtifact{
		Format:           FormatHuggingFace,
		Assets:           []string{"vocab.json"},
		VocabularyDigest: "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
	}
	if err := artifact.Validate(); err != nil {
		t.Fatalf("valid digest rejected: %v", err)
	}
	artifact.VocabularyDigest = "sha256:not-hex"
	if err := artifact.Validate(); err == nil {
		t.Fatal("malformed digest must be rejected")
	}
	artifact.VocabularyDigest = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
	if err := artifact.Validate(); err == nil {
		t.Fatal("digest without sha256 prefix must be rejected")
	}
	artifact.VocabularyDigest = ""
	if err := artifact.Validate(); err != nil {
		t.Fatalf("empty digest (undeclared) must validate: %v", err)
	}
}

func TestModelLoadManifestBuild(t *testing.T) {
	plan := tinyLlamaPlan(t, nil)
	report := &ModelLoadReport{
		Architecture: "llama", DescriptorID: "decoder-only", DescriptorVersion: 1,
		TiedWeights: true, LoadedKeys: 23, TargetDType: "float32",
		SourceDTypes: map[string]int{"float16": 1},
	}
	manifest := ModelManifestFor(plan, report, "rev-test", []string{"vocab.json"}, []string{"model-00002-of-00002.safetensors", "model-00001-of-00002.safetensors"}, "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
	if err := manifest.Validate(); err != nil {
		t.Fatalf("manifest invalid: %v", err)
	}
	if len(manifest.WeightShards) != 2 || manifest.WeightShards[0] != "model-00001-of-00002.safetensors" {
		t.Fatalf("shards must be sorted: %v", manifest.WeightShards)
	}
	if manifest.Architecture != "llama" || manifest.Revision != "rev-test" || !manifest.TiedWeights {
		t.Fatalf("manifest fields wrong: %+v", manifest)
	}
	data, err := json.Marshal(manifest)
	if err != nil {
		t.Fatal(err)
	}
	var roundTrip ModelLoadManifest
	if err := json.Unmarshal(data, &roundTrip); err != nil {
		t.Fatal(err)
	}
	if roundTrip.Architecture != manifest.Architecture || roundTrip.LoadedKeys != manifest.LoadedKeys {
		t.Fatalf("round trip mismatch: %+v", roundTrip)
	}
	var _ = sort.Strings
	var _ = os.Getenv
}
