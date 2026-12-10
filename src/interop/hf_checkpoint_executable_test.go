package interop

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/errs"
)

func hfExecutableTestTokenizer(t *testing.T) *data.HuggingFaceByteLevelTokenizer {
	t.Helper()
	var alphabet [256]rune
	var assigned [256]bool
	for _, r := range [][2]int{{33, 126}, {161, 172}, {174, 255}} {
		for b := r[0]; b <= r[1]; b++ {
			alphabet[b] = rune(b)
			assigned[b] = true
		}
	}
	next := 0
	for b := 0; b < 256; b++ {
		if !assigned[b] {
			alphabet[b] = rune(256 + next)
			next++
		}
	}
	vocab := make(map[string]int64, 260)
	for b := 0; b < 256; b++ {
		vocab[string(alphabet[b])] = int64(b)
	}
	vocab["<|im_start|>"] = 256
	vocab["<|im_end|>"] = 257
	vocab["<|endoftext|>"] = 258
	vocab["Ġa"] = 259
	doc := map[string]any{
		"version": "1.0",
		"added_tokens": []map[string]any{
			{"id": 256, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
			{"id": 257, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
			{"id": 258, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
		},
		"normalizer":     nil,
		"post_processor": nil,
		"pre_tokenizer": map[string]any{
			"type": "Sequence",
			"pretokenizers": []any{
				map[string]any{"type": "Digits", "individual_digits": true},
				map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
			},
		},
		"decoder": map[string]any{"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
		"model": map[string]any{
			"type": "BPE", "dropout": nil, "unk_token": nil, "continuing_subword_prefix": nil,
			"end_of_word_suffix": nil, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
			"vocab":  vocab,
			"merges": []string{"Ġ a"},
		},
	}
	raw, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	tokenizer, err := data.LoadHuggingFaceByteLevelTokenizerJSON(raw)
	if err != nil {
		t.Fatalf("load synthetic HF tokenizer: %v", err)
	}
	return tokenizer
}

func hfExecutableTestEntries(t *testing.T, withLMHead bool) []SafetensorsWriteEntry {
	t.Helper()
	var entries []SafetensorsWriteEntry
	add := func(name string, dims []int64, start float32) {
		entries = append(entries, SafetensorsWriteEntry{Name: name, Tensor: seqF32Tensor(t, dims, start)})
	}
	add("model.embed_tokens.weight", []int64{260, 8}, 0)
	add("model.norm.weight", []int64{8}, 5)
	if withLMHead {
		add("lm_head.weight", []int64{260, 8}, 2)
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

func hfExecutableTestPlan(t *testing.T) *HuggingFacePlan {
	t.Helper()
	plan := tinyLlamaPlan(t, nil)
	plan.VocabularySize = 260
	plan.BOS = []int64{256}
	plan.EOS = []int64{257}
	plan.PAD = []int64{257}
	return plan
}

func TestLoadExecutableHuggingFaceCheckpoint(t *testing.T) {
	tokenizer := hfExecutableTestTokenizer(t)
	dir := t.TempDir()
	entries := hfExecutableTestEntries(t, true)
	defer closeEntries(entries)
	writeCheckpointShardFile(t, dir, ModelBundleWeightsFile, entries)

	loaded, err := LoadExecutableHuggingFaceCheckpoint(context.Background(), hfExecutableTestPlan(t), dir, tokenizer, "test-rev-260", ModelBuildOptions{})
	if err != nil {
		t.Fatalf("LoadExecutableHuggingFaceCheckpoint: %v", err)
	}
	defer loaded.Model.Close()
	wantSummary := "architecture=llama parameters=5352 tensors=21 loaded_keys=21 dtype=float32 load_mode=strict storage=safetensors-eager-copy revision=test-rev-260 vocab=260"
	if loaded.Summary.String() != wantSummary {
		t.Fatalf("summary = %q, want %q", loaded.Summary.String(), wantSummary)
	}
	if loaded.Summary.ParameterCount != 5352 || loaded.Resolution.Layout != CheckpointLayoutSingleFile {
		t.Fatalf("summary/layout = %+v / %s", loaded.Summary, loaded.Resolution.Layout)
	}
	enc, err := loaded.Tokenizer.Encode(context.Background(), "<|im_start|>a")
	if err != nil {
		t.Fatal(err)
	}
	if len(enc.IDs()) != 2 || enc.IDs()[0] != 256 || enc.IDs()[1] != 97 {
		t.Fatalf("tokenizer encode through loaded model = %v, want [256 97]", enc.IDs())
	}
	out := forwardDecoderOnly(t, loaded.Model, []int64{256, 97})
	if len(out) != 520 {
		t.Fatalf("forward output length = %d, want 520 (2 tokens x vocab 260)", len(out))
	}

	// Tied: tanpa lm_head.weight parameter bersama dihitung satu kali.
	tiedDir := t.TempDir()
	tiedEntries := hfExecutableTestEntries(t, false)
	defer closeEntries(tiedEntries)
	writeCheckpointShardFile(t, tiedDir, ModelBundleWeightsFile, tiedEntries)
	tiedLoaded, err := LoadExecutableHuggingFaceCheckpoint(context.Background(), hfExecutableTestPlan(t), tiedDir, tokenizer, "test-rev-tied", ModelBuildOptions{})
	if err != nil {
		t.Fatalf("LoadExecutable tied: %v", err)
	}
	defer tiedLoaded.Model.Close()
	if !tiedLoaded.Report.TiedWeights || tiedLoaded.Summary.ParameterCount != 3272 || tiedLoaded.Summary.TensorCount != 20 {
		t.Fatalf("tied summary = %+v report=%+v", tiedLoaded.Summary, tiedLoaded.Report)
	}
}

func TestLoadExecutableHuggingFaceCheckpointRejections(t *testing.T) {
	tokenizer := hfExecutableTestTokenizer(t)
	emptyDir := t.TempDir()

	t.Run("nil tokenizer", func(t *testing.T) {
		if _, err := LoadExecutableHuggingFaceCheckpoint(context.Background(), hfExecutableTestPlan(t), emptyDir, nil, "rev", ModelBuildOptions{}); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("nil tokenizer error = %v, want ErrInvalidArgument", err)
		}
	})
	t.Run("non-HF tokenizer type rejected", func(t *testing.T) {
		fake, err := data.NewTokenizerFunc(
			func(context.Context, string) (*data.Encoding, error) { return nil, errors.New("unused") },
			func(context.Context, []int64) (string, error) { return "", nil },
			260,
			map[string]int64{"<|im_start|>": 256},
		)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := LoadExecutableHuggingFaceCheckpoint(context.Background(), hfExecutableTestPlan(t), emptyDir, fake, "rev", ModelBuildOptions{}); !errors.Is(err, errs.ErrUnsupportedTokenizer) {
			t.Fatalf("fake tokenizer error = %v, want ErrUnsupportedTokenizer", err)
		}
	})
	t.Run("vocab size mismatch", func(t *testing.T) {
		plan := hfExecutableTestPlan(t)
		plan.VocabularySize = 11
		loaded, err := LoadExecutableHuggingFaceCheckpoint(context.Background(), plan, emptyDir, tokenizer, "rev", ModelBuildOptions{})
		if loaded != nil {
			t.Fatal("vocab mismatch must not publish a loaded model")
		}
		if !errors.Is(err, errs.ErrIncompatibleTokenizer) {
			t.Fatalf("vocab mismatch error = %v, want ErrIncompatibleTokenizer", err)
		}
	})
	t.Run("plan bos is not special", func(t *testing.T) {
		plan := hfExecutableTestPlan(t)
		plan.BOS = []int64{200}
		if _, err := LoadExecutableHuggingFaceCheckpoint(context.Background(), plan, emptyDir, tokenizer, "rev", ModelBuildOptions{}); !errors.Is(err, errs.ErrIncompatibleTokenizer) {
			t.Fatalf("bos mismatch error = %v, want ErrIncompatibleTokenizer", err)
		}
	})
}
