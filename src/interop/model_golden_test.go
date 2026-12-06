package interop

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// Golden di file ini mem-pin perilaku implementasi saat ini pada fixture
// sintetis (bobot bukan model terlatih; urutan token tidak bermakna
// linguistik). Fungsinya regresi: perubahan semantik pada jalur
// load->forward->generate harus terlihat.

// goldenRunTokens menjalankan forward satu urutan token dan mengembalikan
// logits datar [1, seq, vocab].
func goldenRunTokens(model *transformer.DecoderOnlyModel, tokens []int64) ([]float32, []int64, error) {
	tape, err := nn.NewTape()
	if err != nil {
		return nil, nil, err
	}
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		return nil, nil, err
	}
	tokenTensor, err := tensor.From(tokens, int64(1), int64(len(tokens)))
	if err != nil {
		return nil, nil, err
	}
	defer tokenTensor.Close()
	input, err := tape.NewVariable(tokenTensor, false)
	if err != nil {
		return nil, nil, err
	}
	output, err := model.Forward(ctx, input, nil)
	if err != nil {
		return nil, nil, err
	}
	value, err := output.Value()
	if err != nil {
		return nil, nil, err
	}
	defer value.Close()
	meta, err := value.Metadata()
	if err != nil {
		return nil, nil, err
	}
	values, err := tensor.Read[float32](value)
	if err != nil {
		return nil, nil, err
	}
	return values, meta.Shape().Dims(), nil
}

// goldenForwardFn membungkus DecoderOnlyModel untuk generation.Generator.
// Model hasil konstruksi tidak punya jalur incremental KV-cache, jadi cache
// diabaikan dan seluruh konteks di-forward ulang setiap langkah (full
// recompute). Mengembalikan cache nil berarti Generator mempertahankan
// cache sebelumnya (yang tetap nil).
func goldenForwardFn(model *transformer.DecoderOnlyModel) func(ctx context.Context, inputIDs []int64, cache *generation.KVCache) (*tensor.Tensor, *generation.KVCache, error) {
	return func(_ context.Context, inputIDs []int64, _ *generation.KVCache) (*tensor.Tensor, *generation.KVCache, error) {
		values, dims, err := goldenRunTokens(model, inputIDs)
		if err != nil {
			return nil, nil, err
		}
		out, err := tensor.From(values, dims...)
		if err != nil {
			return nil, nil, err
		}
		return out, nil, nil
	}
}

func goldenGreedy(t *testing.T, model *transformer.DecoderOnlyModel, prompt []int64, maxNew int) []int64 {
	t.Helper()
	gen := generation.NewGenerator(goldenForwardFn(model), generation.SamplingConfig{
		Temperature: 0, RepetitionPenalty: 1, Seed: 42,
	})
	results, err := gen.Generate(context.Background(), prompt, generation.StopOnMaxTokens(maxNew))
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	ids := make([]int64, len(results))
	for i, r := range results {
		ids[i] = r.TokenID
	}
	return ids
}

// goldenGenerationLogitTolerance adalah batas drift terlonggar yang dipakai
// golden logits di paket transformer (1e-6 amd64, 2e-5 arsitektur lain).
// Margin greedy diuji terhadap dua kali nilai ini.
const goldenGenerationLogitTolerance = 2e-5

// goldenGreedyMargins menjalankan greedy decode (temperature 0, repetition
// penalty 1) dengan forward penuh dan mengembalikan token plus selisih logit
// top1-top2 pada setiap langkah. Ini mengukur margin keputusan secara
// eksplisit, bukan hanya hasil akhirnya.
func goldenGreedyMargins(t *testing.T, model *transformer.DecoderOnlyModel, prompt []int64, maxNew int) ([]int64, []float64) {
	t.Helper()
	contextIDs := append([]int64(nil), prompt...)
	ids := make([]int64, 0, maxNew)
	margins := make([]float64, 0, maxNew)
	for step := 0; step < maxNew; step++ {
		values, dims, err := goldenRunTokens(model, contextIDs)
		if err != nil {
			t.Fatalf("step %d forward: %v", step, err)
		}
		if len(dims) != 3 || dims[0] != 1 || dims[1] <= 0 || dims[2] <= 0 {
			t.Fatalf("step %d logits dims = %v, want [1, seq, vocab]", step, dims)
		}
		last := values[(dims[1]-1)*dims[2] : dims[1]*dims[2]]
		top, second := math.Inf(-1), math.Inf(-1)
		var id int64
		for index, value := range last {
			score := float64(value)
			if score > top {
				second = top
				top = score
				id = int64(index)
			} else if score > second {
				second = score
			}
		}
		ids = append(ids, id)
		margins = append(margins, top-second)
		contextIDs = append(contextIDs, id)
	}
	return ids, margins
}

func TestGoldenGenerationBuiltModel(t *testing.T) {
	ctx := context.Background()
	plan := tinyLlamaPlan(t, nil)
	srcDir := t.TempDir()
	entries := hfEntries(t, true, false)
	defer closeEntries(entries)
	index := writeTwoShards(t, srcDir, entries)
	model, _, err := BuildAndLoadDecoderOnlyModel(ctx, plan, srcDir, index, ModelBuildOptions{})
	if err != nil {
		t.Fatalf("BuildAndLoad: %v", err)
	}
	defer model.Close()
	got := goldenGreedy(t, model, []int64{1, 4, 2}, 6)
	want := []int64{10, 10, 10, 10, 10, 10}
	if len(got) != len(want) {
		t.Fatalf("golden generation = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("golden generation[%d] = %d, want %d (full %v)", i, got[i], want[i], got)
		}
	}
	// Determinisme: run kedua menghasilkan urutan yang sama.
	again := goldenGreedy(t, model, []int64{1, 4, 2}, 6)
	for i := range want {
		if again[i] != got[i] {
			t.Fatalf("generation not deterministic at %d", i)
		}
	}
	// Margin argmax tiap langkah greedy harus jauh di atas toleransi drift
	// numerik; hasil yang sama belum tentu keputusan yang robust.
	marginIDs, margins := goldenGreedyMargins(t, model, []int64{1, 4, 2}, 6)
	for i := range want {
		if marginIDs[i] != got[i] {
			t.Fatalf("margin replay step %d = %d, generator = %d", i, marginIDs[i], got[i])
		}
	}
	minMargin := math.Inf(1)
	for i, margin := range margins {
		if margin <= 2*goldenGenerationLogitTolerance {
			t.Fatalf("greedy margin step %d = %g, must exceed 2x logit tolerance %g", i, margin, goldenGenerationLogitTolerance)
		}
		if margin < minMargin {
			minMargin = margin
		}
	}
	t.Logf("greedy min top1-top2 margin = %g over %d steps", minMargin, len(margins))
}

// TestGoldenEndToEndTokenizeGenerateDecode membuktikan satu jalur utuh:
// teks -> tokenizer (factory T6.3) -> IDs -> DecoderOnlyModel hasil
// konstruksi deskriptor -> generation greedy -> decode teks.
func TestGoldenEndToEndTokenizeGenerateDecode(t *testing.T) {
	ctx := context.Background()
	desc, ok := transformer.LookupArchitecture("decoder-only", 0)
	if !ok {
		t.Fatal("decoder-only descriptor missing")
	}
	tok, err := data.NewTokenizerFromConfig(data.NewTokenizerConfig(), data.TokenizerAlgorithmByte)
	if err != nil {
		t.Fatal(err)
	}
	if tok.VocabSize() != 263 {
		t.Fatalf("byte tokenizer vocab = %d, want 263", tok.VocabSize())
	}
	enc, err := tok.Encode(ctx, "Hi")
	if err != nil {
		t.Fatal(err)
	}
	promptIDs := enc.IDs()
	wantPrompt := []int64{0, 79, 112, 1} // [BOS], 'H', 'i', [EOS]
	if len(promptIDs) != len(wantPrompt) {
		t.Fatalf("encoded ids = %v, want %v", promptIDs, wantPrompt)
	}
	for i := range wantPrompt {
		if promptIDs[i] != wantPrompt[i] {
			t.Fatalf("encoded ids = %v, want %v", promptIDs, wantPrompt)
		}
	}
	model, err := transformer.NewDecoderOnlyModel("model", desc, transformer.ModelConfig{
		VocabularySize: tok.VocabSize(), HiddenDim: 8, Layers: 1, QueryHeads: 2, KeyValueHeads: 1,
		IntermediateDim: 16, MaxSeqLen: 64, DType: dtype.Float32, RNG: nn.NewRNG(7),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	got := goldenGreedy(t, model, promptIDs, 4)
	want := []int64{101, 235, 168, 238}
	if len(got) != len(want) {
		t.Fatalf("golden e2e generation = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("golden e2e generation[%d] = %d, want %d (full %v)", i, got[i], want[i], got)
		}
	}
	decodedPrompt, err := tok.Decode(ctx, promptIDs)
	if err != nil {
		t.Fatal(err)
	}
	if decodedPrompt != "Hi" {
		t.Fatalf("decoded prompt = %q, want %q", decodedPrompt, "Hi")
	}
	decodedGen, err := tok.Decode(ctx, got)
	if err != nil {
		t.Fatal(err)
	}
	if wantGen := string([]byte{0x5e, 0xe4, 0xa1, 0xe7}); decodedGen != wantGen {
		t.Fatalf("decoded generation bytes = %q, want %q", decodedGen, wantGen)
	}
}

// TestModelSupportMatrixConsistency memin baris matriks publik
// (MODEL_INTEROP.md): tiga model_type decoder-only tervalidasi sebagai
// experimental yang dapat dibangun, bert/gpt2 tetap planned dan ditolak,
// dan ketiga deskriptor konstruksi internal terdaftar.
func TestModelSupportMatrixConsistency(t *testing.T) {
	for _, tc := range []struct{ modelType, class string }{
		{"llama", "LlamaForCausalLM"},
		{"mistral", "MistralForCausalLM"},
		{"qwen2", "Qwen2ForCausalLM"},
	} {
		arch, err := ValidateHuggingFaceArchitecture(tc.modelType, tc.class, dtype.Float32)
		if err != nil {
			t.Fatalf("%s/%s must validate as experimental: %v", tc.modelType, tc.class, err)
		}
		if arch.Status != StatusExperimental {
			t.Fatalf("%s status = %v, want experimental", tc.modelType, arch.Status)
		}
	}
	for _, tc := range []struct{ modelType, class string }{
		{"bert", "BertModel"},
		{"gpt2", "GPT2LMHeadModel"},
	} {
		if _, err := ValidateHuggingFaceArchitecture(tc.modelType, tc.class, dtype.Float32); err == nil {
			t.Fatalf("%s/%s is planned and must be rejected", tc.modelType, tc.class)
		}
	}
	for _, id := range []string{"encoder", "decoder-only", "encoder-decoder"} {
		desc, ok := transformer.LookupArchitecture(id, 0)
		if !ok || transformer.ArchitectureVersion != desc.Version {
			t.Fatalf("descriptor %q missing or version mismatch", id)
		}
	}
}

// TestBuildAndLoadMistralQwen2LayoutParity membuktikan setiap arsitektur
// decoder-only eksperimental tambahan (mistral, qwen2) punya fixture
// load+paritas sendiri: checkpoint sintetis yang sama dimuat melalui plan
// masing-masing dan menghasilkan forward yang identik.
func TestBuildAndLoadMistralQwen2LayoutParity(t *testing.T) {
	ctx := context.Background()
	srcDir := t.TempDir()
	entries := hfEntries(t, true, false)
	defer closeEntries(entries)
	index := writeTwoShards(t, srcDir, entries)
	plans := map[string]*HuggingFacePlan{
		"llama":   tinyLlamaPlan(t, nil),
		"mistral": tinyPlanForType(t, "mistral", "MistralForCausalLM"),
		"qwen2":   tinyPlanForType(t, "qwen2", "Qwen2ForCausalLM"),
	}
	var reference []float32
	for _, name := range []string{"llama", "mistral", "qwen2"} {
		model, _, err := BuildAndLoadDecoderOnlyModel(ctx, plans[name], srcDir, index, ModelBuildOptions{})
		if err != nil {
			t.Fatalf("%s BuildAndLoad: %v", name, err)
		}
		got := forwardDecoderOnly(t, model, []int64{1, 4, 2, 7})
		_ = model.Close()
		if reference == nil {
			reference = got
			continue
		}
		if len(got) != len(reference) {
			t.Fatalf("%s forward length %d, want %d", name, len(got), len(reference))
		}
		for i := range reference {
			if diff := got[i] - reference[i]; diff > 1e-6 || diff < -1e-6 {
				t.Fatalf("%s forward mismatch at %d: got %v want %v", name, i, got[i], reference[i])
			}
		}
	}
}

func tinyPlanForType(t *testing.T, modelType, class string) *HuggingFacePlan {
	t.Helper()
	arch, err := ValidateHuggingFaceArchitecture(modelType, class, dtype.Float32)
	if err != nil {
		t.Fatalf("ValidateHuggingFaceArchitecture(%s): %v", modelType, err)
	}
	return &HuggingFacePlan{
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
}

func TestValidateShardFileName(t *testing.T) {
	for _, name := range []string{"model.safetensors", "model-00001-of-00002.safetensors", "weights.gguf"} {
		if err := validateShardFileName(name); err != nil {
			t.Errorf("%q must be accepted: %v", name, err)
		}
	}
	for _, name := range []string{"", ".", "..", "../evil.safetensors", "sub/model.safetensors", "/abs/model.safetensors", `..\evil.safetensors`, `sub\model.safetensors`} {
		if err := validateShardFileName(name); err == nil {
			t.Errorf("%q must be rejected on every platform", name)
		}
	}
}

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
