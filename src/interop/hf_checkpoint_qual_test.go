package interop

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// Pin kualifikasi T32.5 untuk HuggingFaceTB/SmolLM2-135M-Instruct.
const (
	smolLM2PinnedRevision = "83212e1e2b3cfd6958f3707877bb878945dea8ee"
)

// Digest SHA-256 berkas snapshot terpin (dihitung saat kualifikasi
// dikembangkan dari berkas yang diunduh pada revisi di atas).
var smolLM2PinnedDigests = map[string]string{
	"config.json":             "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
	"generation_config.json":  "87b916edaaab66b3899b9d0dd0752727dff6666686da0504d89ae0a6e055a013",
	"merges.txt":              "0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510",
	"model.safetensors":       "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
	"special_tokens_map.json": "2b7379f3ae813529281a5c602bc5a11c1d4e0a99107aaa597fe936c1e813ca52",
	"tokenizer.json":          "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
	"tokenizer_config.json":   "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
	"vocab.json":              "82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79",
}

func smolLM2QualDigest(path string) (string, error) {
	file, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer file.Close()
	hash := sha256.New()
	if _, err := io.Copy(hash, file); err != nil {
		return "", err
	}
	return hex.EncodeToString(hash.Sum(nil)), nil
}

func loadSmolLM2QualTokenizer(t *testing.T, path string) *data.HuggingFaceByteLevelTokenizer {
	t.Helper()
	tokenizer, err := data.LoadHuggingFaceByteLevelTokenizerFile(path)
	if err != nil {
		t.Fatalf("load pinned tokenizer.json: %v", err)
	}
	return tokenizer
}

func smolLM2QualParameterValue(t *testing.T, model *transformer.DecoderOnlyModel, logical string, flatIndex int) float32 {
	t.Helper()
	actual, ok := model.ParameterNameMap()[logical]
	if !ok {
		t.Fatalf("logical parameter %q not in parameter name map", logical)
	}
	for _, named := range model.Parameters() {
		if named.Name != actual {
			continue
		}
		value, err := named.Parameter.Snapshot()
		if err != nil {
			t.Fatalf("snapshot parameter %q: %v", logical, err)
		}
		values, err := tensor.Read[float32](value)
		_ = value.Close()
		if err != nil {
			t.Fatalf("read parameter %q: %v", logical, err)
		}
		if flatIndex < 0 || flatIndex >= len(values) {
			t.Fatalf("parameter %q flat index %d outside %d elements", logical, flatIndex, len(values))
		}
		return values[flatIndex]
	}
	t.Fatalf("actual parameter %q for logical %q not found", actual, logical)
	return 0
}

// TestSmolLM2PinnedCheckpointQualification adalah gerbang T32.5:
// ia memuat checkpoint terpin SmolLM2-135M-Instruct melalui jalur
// executable Go asli (resolver T32.2, binding T32.3, budget/metrik
// T32.4) dan membandingkan sampel parameter serta output forward
// terhadap nilai referensi independen yang dihitung dengan
// safetensors/PyTorch+transformers dari berkas yang sama.
//
// Test ini env-gated seperti kualifikasi GGUF TASK_30: atur
// GOTORCH_SMOLLM2_CHECKPOINT_DIR ke direktori berisi snapshot terpin
// revisi 83212e1e… (config.json, generation_config.json,
// model.safetensors, tokenizer.json, tokenizer_config.json,
// vocab.json, merges.txt, special_tokens_map.json). Tanpa variabel
// itu test dilewati; CI tidak mengunduh checkpoint.
func TestSmolLM2PinnedCheckpointQualification(t *testing.T) {
	dir := os.Getenv("GOTORCH_SMOLLM2_CHECKPOINT_DIR")
	if dir == "" {
		t.Skip("GOTORCH_SMOLLM2_CHECKPOINT_DIR not set; pinned checkpoint qualification skipped")
	}
	for name, want := range smolLM2PinnedDigests {
		got, err := smolLM2QualDigest(filepath.Join(dir, name))
		if err != nil {
			t.Fatalf("digest %s: %v", name, err)
		}
		if got != want {
			t.Fatalf("digest %s = %s, want pinned %s", name, got, want)
		}
	}

	config, err := ReadHuggingFaceConfigFile(filepath.Join(dir, HuggingFaceConfigFileName), DefaultHuggingFaceLimits())
	if err != nil {
		t.Fatalf("read pinned config: %v", err)
	}
	generation, err := ReadHuggingFaceGenerationFile(filepath.Join(dir, HuggingFaceGenerationFileName), DefaultHuggingFaceLimits())
	if err != nil {
		t.Fatalf("read pinned generation config: %v", err)
	}
	plan, err := ResolveHuggingFacePlan(config, generation)
	if err != nil {
		t.Fatalf("resolve pinned plan: %v", err)
	}
	if plan.Architecture.ModelType != "llama" || plan.VocabularySize != 49152 || plan.ModelDim != 576 ||
		plan.HiddenDim != 1536 || plan.Layers != 30 || plan.QueryHeads != 9 || plan.KeyValueHeads != 3 ||
		plan.HeadDim != 64 || plan.MaxPositionEmbeddings != 8192 || !plan.TieWordEmbeddings || plan.DType != dtype.BFloat16 {
		t.Fatalf("pinned plan mismatch: %+v", plan)
	}

	tokenizerPath := os.Getenv("GOTORCH_SMOLLM2_TOKENIZER_JSON")
	if tokenizerPath == "" {
		tokenizerPath = filepath.Join(dir, "tokenizer.json")
	}
	// Tokenizer dimuat lewat data package oleh test paritas khusus;
	// di sini cukup parser yang sama melalui interop test helper di
	// file kualifikasi ini.
	tokenizer := loadSmolLM2QualTokenizer(t, tokenizerPath)

	preResolution, err := ResolveCheckpointIndex(dir, DefaultSafetensorsIndexLimits(), DefaultSafetensorsLimits())
	if err != nil {
		t.Fatalf("pre-resolve pinned checkpoint: %v", err)
	}
	skeleton, err := checkpointSkeletonBytes(plan, dtype.Float32, true, false)
	if err != nil {
		t.Fatal(err)
	}
	materialized, err := checkpointMaterializedEstimate(preResolution.tensors, dtype.Float32)
	if err != nil {
		t.Fatal(err)
	}
	heapBudget, err := checkedArtifactAdd(skeleton, materialized)
	if err != nil {
		t.Fatal(err)
	}
	budget, err := memory.NewBudget(memory.BudgetConfig{
		Limits: memory.BudgetLimits{HeapBytes: heapBudget},
		Policy: memory.PressureReject,
	})
	if err != nil {
		t.Fatal(err)
	}

	loaded, err := LoadExecutableHuggingFaceCheckpoint(
		context.Background(), plan, dir, tokenizer, smolLM2PinnedRevision,
		ModelBuildOptions{CollectLoadMetrics: true, MemoryBudget: budget},
	)
	if err != nil {
		t.Fatalf("load executable pinned checkpoint: %v", err)
	}
	defer loaded.Model.Close()

	if loaded.Summary.Architecture != "llama" || loaded.Summary.ParameterCount != 134515008 ||
		loaded.Summary.TensorCount != 272 || loaded.Summary.LoadedKeys != 272 ||
		loaded.Summary.DType != "float32" || loaded.Summary.LoadMode != "strict" ||
		loaded.Summary.StorageMode != CheckpointStorageModeSafetensorsEagerCopy ||
		loaded.Summary.SourceRevision != smolLM2PinnedRevision || loaded.Summary.VocabularySize != 49152 {
		t.Fatalf("pinned summary = %+v", loaded.Summary)
	}
	if !loaded.Report.TiedWeights {
		t.Fatalf("pinned report must be tied: %+v", loaded.Report)
	}
	if loaded.Report.ConvertedKeys != 272 {
		t.Fatalf("pinned converted keys = %d, want 272 (all BF16 sources)", loaded.Report.ConvertedKeys)
	}
	if loaded.Model.Head == nil || loaded.Model.Head.WeightParameter() != loaded.Model.Embedding.Weight {
		t.Fatal("tied pinned model head must share the embedding parameter")
	}
	if loaded.Report.Metrics == nil || len(loaded.Report.Metrics.Phases) != 5 {
		t.Fatalf("pinned metrics = %+v, want 5 phases", loaded.Report.Metrics)
	}
	for _, phase := range loaded.Report.Metrics.Phases {
		t.Logf("phase %-16s duration=%dns heapAfter=%d residentAfter=%d allocDelta=%d",
			phase.Phase, phase.DurationNanos, phase.HeapAllocAfter, phase.ResidentAfterBytes, phase.AllocDeltaBytes)
	}
	if usage := budget.Stats().Usage.HeapBytes; usage != 0 {
		t.Fatalf("budget usage after pinned load = %d, want 0 (admission released)", usage)
	}

	// Sampel parameter terhadap nilai safetensors referensi (BF16→F32
	// eksak untuk nilai yang dinyatakan).
	samples := []struct {
		logical string
		index   int
		want    float32
	}{
		{"embedding.weight", 0, -0.10595703125},
		{"embedding.weight", 1, 0.0341796875},
		{"embedding.weight", 2, 0.047607421875},
		{"embedding.weight", 3, -0.02392578125},
		{"final_norm.weight", 0, 1.7578125},
		{"final_norm.weight", 3, 1.6015625},
		{"layers.0.norm1.weight", 0, 0.01397705078125},
		{"layers.29.feed_forward.down.weight", 0, -0.259765625},
		{"layers.29.feed_forward.down.weight", 1000, 0.07763671875},
		{"layers.29.feed_forward.down.weight", 884735, 0.0791015625},
	}
	for _, sample := range samples {
		got := smolLM2QualParameterValue(t, loaded.Model, sample.logical, sample.index)
		if got != sample.want {
			t.Fatalf("parameter %s[%d] = %v, want %v", sample.logical, sample.index, got, sample.want)
		}
	}

	prompt := "The capital of France is"
	enc, err := loaded.Tokenizer.Encode(context.Background(), prompt)
	if err != nil {
		t.Fatal(err)
	}
	wantPromptIDs := []int64{504, 3575, 282, 4649, 314}
	if !reflect.DeepEqual(enc.IDs(), wantPromptIDs) {
		t.Fatalf("prompt ids = %v, want %v", enc.IDs(), wantPromptIDs)
	}

	argmaxLast := func(logits []float32, positions int) (int, float32) {
		start := (positions - 1) * plan.VocabularySize
		bestID, bestValue := 0, float32(math.Inf(-1))
		for i := 0; i < plan.VocabularySize; i++ {
			if value := logits[start+i]; value > bestValue {
				bestID, bestValue = i, value
			}
		}
		return bestID, bestValue
	}

	first := forwardDecoderOnly(t, loaded.Model, wantPromptIDs)
	second := forwardDecoderOnly(t, loaded.Model, wantPromptIDs)
	if !reflect.DeepEqual(first, second) {
		t.Fatal("forward is not deterministic across repeated runs on the same pinned weights")
	}
	for _, value := range first {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			t.Fatalf("forward produced non-finite logit %v", value)
		}
	}
	nextID, topLogit := argmaxLast(first, len(wantPromptIDs))
	const wantTopLogit = 15.965490341186523
	if nextID != 7042 {
		t.Fatalf("next token = %d (top logit %v), want reference argmax 7042", nextID, topLogit)
	}
	if diff := math.Abs(float64(topLogit) - wantTopLogit); diff > 0.05 {
		t.Fatalf("top logit = %v, want %v within 0.05 (diff %v)", topLogit, wantTopLogit, diff)
	}
	t.Logf("pinned forward top token=%d logit=%v", nextID, topLogit)

	sequence := append([]int64(nil), wantPromptIDs...)
	var generated []int64
	for step := 0; step < 4; step++ {
		logits := forwardDecoderOnly(t, loaded.Model, sequence)
		id, _ := argmaxLast(logits, len(sequence))
		generated = append(generated, int64(id))
		sequence = append(sequence, int64(id))
	}
	wantGenerated := []int64{7042, 30, 7042, 314}
	if !reflect.DeepEqual(generated, wantGenerated) {
		t.Fatalf("greedy generated ids = %v, want reference %v", generated, wantGenerated)
	}
}
