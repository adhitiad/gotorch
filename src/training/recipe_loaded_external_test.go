package training_test

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"path/filepath"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/training"
)

// Test eksternal T34.2: model kecil dimuat lewat jalur TASK_32 yang sama
// dengan kualifikasi SmolLM2 (LoadExecutableHuggingFaceCheckpoint:
// SafeTensors tunggal -> rakitan terikat ketat -> tokenizer ByteLevel
// terparitas), lalu dilatih lewat LoadedModelRecipe. File ini package
// training_test karena interop mengimpor training (cycle untuk test
// internal).

func t34ExternalTokenizer(t *testing.T) *data.HuggingFaceByteLevelTokenizer {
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
			"vocab": vocab, "merges": []string{"Ġ a"},
		},
	}
	raw, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	tokenizer, err := data.LoadHuggingFaceByteLevelTokenizerJSON(raw)
	if err != nil {
		t.Fatalf("load synthetic tokenizer: %v", err)
	}
	return tokenizer
}

func t34ExternalEntries(t *testing.T) []interop.SafetensorsWriteEntry {
	t.Helper()
	var entries []interop.SafetensorsWriteEntry
	add := func(name string, dims []int64, seed int) {
		count := 1
		for _, d := range dims {
			count *= int(d)
		}
		values := make([]float32, count)
		for i := range values {
			values[i] = float32(math.Sin(float64(i*31+seed*101)) * 0.05)
		}
		tt, err := tensor.From(values, dims...)
		if err != nil {
			t.Fatal(err)
		}
		entries = append(entries, interop.SafetensorsWriteEntry{Name: name, Tensor: tt})
	}
	add("model.embed_tokens.weight", []int64{260, 8}, 1)
	add("model.norm.weight", []int64{8}, 2)
	for layer := 0; layer < 2; layer++ {
		prefix := fmt.Sprintf("model.layers.%d.", layer)
		base := 10 + layer*10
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

func TestT34LoadedCheckpointTrainsEndToEnd(t *testing.T) {
	ctx := context.Background()
	tokenizer := t34ExternalTokenizer(t)
	arch, err := interop.ValidateHuggingFaceArchitecture("llama", "LlamaForCausalLM", dtype.Float32)
	if err != nil {
		t.Fatal(err)
	}
	plan := &interop.HuggingFacePlan{
		Architecture:          arch,
		DType:                 dtype.Float32,
		VocabularySize:        260,
		ModelDim:              8,
		HiddenDim:             16,
		QueryHeads:            2,
		KeyValueHeads:         1,
		HeadDim:               4,
		Layers:                2,
		MaxPositionEmbeddings: 128,
		RoPETheta:             10000,
		BOS:                   []int64{256},
		EOS:                   []int64{257},
		PAD:                   []int64{257},
		TieWordEmbeddings:     true,
		HasTieWordEmbeddings:  true,
	}
	dir := t.TempDir()
	entries := t34ExternalEntries(t)
	defer func() {
		for _, e := range entries {
			_ = e.Tensor.Close()
		}
	}()
	if err := interop.WriteSafetensorsFile(filepath.Join(dir, "model.safetensors"), entries, nil, interop.DefaultSafetensorsLimits()); err != nil {
		t.Fatal(err)
	}
	loaded, err := interop.LoadExecutableHuggingFaceCheckpoint(ctx, plan, dir, tokenizer, "t34-tiny-rev", interop.ModelBuildOptions{})
	if err != nil {
		t.Fatalf("LoadExecutableHuggingFaceCheckpoint: %v", err)
	}
	defer func() { _ = loaded.Model.Close() }()
	if !loaded.Report.TiedWeights {
		t.Fatalf("fixture harus tied seperti SmolLM2: %+v", loaded.Report)
	}

	jsonl := "{\"instruction\":\"Say the number one.\",\"input\":\"\",\"output\":\"One.\"}\n" +
		"{\"instruction\":\"Add one and one.\",\"input\":\"\",\"output\":\"Two.\"}\n"
	dataset, err := data.NewSourceDataset(ctx, data.NewJSONLSourceFromReader(strings.NewReader(jsonl)), 10)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = dataset.Close() }()
	tmpl, ok := data.LookupChatTemplate("chatml/1")
	if !ok {
		t.Fatal("chatml/1 tidak ditemukan")
	}
	collate, err := data.NewInstructionCollateWithConfig(tokenizer, data.InstructionCollateConfig{
		MaxLen: 128, Truncate: data.TruncateNone, Template: tmpl,
		TokenizerRevision: "synthetic-t34/1", StartToken: "<|im_start|>",
		EOSToken: "<|im_end|>", PadToken: "<|endoftext|>",
	})
	if err != nil {
		t.Fatal(err)
	}
	sampler, err := data.NewSequentialSampler(2)
	if err != nil {
		t.Fatal(err)
	}
	batcher, err := data.NewBatcher(2, data.KeepLast, collate.Collate)
	if err != nil {
		t.Fatal(err)
	}
	loader, err := data.NewDataLoader(batcher, dataset, sampler, 1, 0)
	if err != nil {
		t.Fatal(err)
	}

	cfg := training.DefaultRecipeConfig()
	cfg.Epochs = 6
	cfg.Seed = 7
	cfg.LearningRate = 0.03
	cfg.Optimizer = "adam"
	cfg.Scheduler = "constant"
	recipe, err := training.NewLoadedModelRecipe(cfg, loaded.Model, loaded.Tokenizer, loader, sampler, training.LoadedModelIdentity{
		SourceRevision:    loaded.Summary.SourceRevision,
		TokenizerRevision: "synthetic-t34/1",
		TemplateVersion:   "chatml/1",
	}, nil)
	if err != nil {
		t.Fatalf("NewLoadedModelRecipe: %v", err)
	}
	defer func() { _ = recipe.Close() }()

	embeddingBefore := t34ExternalParam(t, loaded, "embedding.weight")
	result, err := recipe.Train(ctx)
	if err != nil {
		t.Fatalf("Train: %v", err)
	}
	if result.EpochsCompleted != 6 || len(result.EpochResults) != 6 {
		t.Fatalf("result=%+v", result)
	}
	firstLoss := result.EpochResults[0].Loss
	finalLoss := result.EpochResults[5].Loss
	t.Logf("epoch losses: first=%g final=%g", firstLoss, finalLoss)
	for i, er := range result.EpochResults {
		if math.IsNaN(er.Loss) || math.IsInf(er.Loss, 0) {
			t.Fatalf("epoch %d loss non-finite: %g", i, er.Loss)
		}
	}
	if !(finalLoss < firstLoss) {
		t.Fatalf("loss tidak menurun pada fixture overfit kecil: first=%g final=%g", firstLoss, finalLoss)
	}
	embeddingAfter := t34ExternalParam(t, loaded, "embedding.weight")
	changed := false
	for i := range embeddingBefore {
		if embeddingBefore[i] != embeddingAfter[i] {
			changed = true
		}
		if math.IsNaN(float64(embeddingAfter[i])) || math.IsInf(float64(embeddingAfter[i]), 0) {
			t.Fatal("embedding non-finite setelah train")
		}
	}
	if !changed {
		t.Fatal("embedding tied tidak berubah setelah training")
	}
	eval, err := recipe.Evaluate(ctx)
	if err != nil {
		t.Fatalf("Evaluate: %v", err)
	}
	if !(eval.Loss > 0) || math.IsNaN(eval.Loss) {
		t.Fatalf("eval loss=%g", eval.Loss)
	}
	t.Logf("eval loss=%g summary=%s", eval.Loss, loaded.Summary.String())
}

func t34ExternalParam(t *testing.T, loaded *interop.LoadedCheckpointModel, logical string) []float32 {
	t.Helper()
	actual, ok := loaded.Model.ParameterNameMap()[logical]
	if !ok {
		t.Fatalf("logical %q tidak ada di parameter map", logical)
	}
	for _, named := range loaded.Model.Parameters() {
		if named.Name == actual {
			values, err := tensor.Read[float32](named.Parameter.Value())
			if err != nil {
				t.Fatal(err)
			}
			return append([]float32(nil), values...)
		}
	}
	t.Fatalf("parameter aktual %q tidak ditemukan", actual)
	return nil
}
