package interop

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"sort"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// TestSmolLM2PinnedIncrementalTimingT44 adalah harness timing inkremental
// SmolLM2 terpin untuk TASK_44 T44.3. Seperti harness T37.2, harness ini
// env-gated (GOTORCH_SMOLLM2_CHECKPOINT_DIR wajib terpin dan digest
// diverifikasi sebelum load), tetapi menjalur ForwardWithKV yang
// sebenarnya: prefill prompt sekali, lalu satu token per langkah dengan
// KVState yang sama. Gerbang correctness berjalan sebelum timing apa pun:
// argmax tiap langkah harus sama dengan jalur full-forward pada urutan
// yang sama, token pertama 7042 dengan top logit dalam 0.05 dari referensi
// 15.965490341186523, dan empat token greedy [7042 30 7042 314]. Hasil
// dicetak sebagai log T44KV; angka ini hanya publishable dari tree bersih
// (lihat audit TASK_44_PERFORMANCE_T44.3.md).
func TestSmolLM2PinnedIncrementalTimingT44(t *testing.T) {
	dir := os.Getenv("GOTORCH_SMOLLM2_CHECKPOINT_DIR")
	if dir == "" {
		t.Skip("GOTORCH_SMOLLM2_CHECKPOINT_DIR not set; pinned SmolLM2 incremental timing skipped")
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
	if plan.Architecture.ModelType != "llama" || plan.VocabularySize != 49152 || plan.Layers != 30 {
		t.Fatalf("pinned plan mismatch: %+v", plan)
	}

	tokenizerPath := os.Getenv("GOTORCH_SMOLLM2_TOKENIZER_JSON")
	if tokenizerPath == "" {
		tokenizerPath = filepath.Join(dir, "tokenizer.json")
	}
	tokenizer := loadSmolLM2QualTokenizer(t, tokenizerPath)

	loadStart := time.Now()
	loaded, err := LoadExecutableHuggingFaceCheckpoint(
		context.Background(), plan, dir, tokenizer, smolLM2PinnedRevision,
		ModelBuildOptions{CollectLoadMetrics: true},
	)
	if err != nil {
		t.Fatalf("load executable pinned checkpoint: %v", err)
	}
	defer loaded.Model.Close()
	loadWallMs := float64(time.Since(loadStart)) / float64(time.Millisecond)
	var mem runtime.MemStats
	runtime.ReadMemStats(&mem)
	t.Logf("T44KV load_wall_ms=%.1f gomaxprocs=%d heap_alloc_after_load=%d summary_params=%d summary_tensors=%d",
		loadWallMs, runtime.GOMAXPROCS(0), mem.HeapAlloc, loaded.Summary.ParameterCount, loaded.Summary.TensorCount)
	if loaded.Report.Metrics != nil {
		for _, phase := range loaded.Report.Metrics.Phases {
			t.Logf("T44KV phase=%s duration_ms=%.3f", phase.Phase, float64(phase.DurationNanos)/1e6)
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
	wantGenerated := []int64{7042, 30, 7042, 314}
	lastRowArgmax := func(logits []float32, positions int) (int, float32) {
		start := (positions - 1) * plan.VocabularySize
		bestID, bestValue := 0, float32(math.Inf(-1))
		for i := 0; i < plan.VocabularySize; i++ {
			if value := logits[start+i]; value > bestValue {
				bestID, bestValue = i, value
			}
		}
		return bestID, bestValue
	}

	// Satu generasi inkremental penuh dengan state baru. prefillMs adalah
	// panggilan ForwardWithKV pertama (seluruh prompt); decodeMs per
	// langkah berikutnya mengumpan tepat satu token. Pemeriksaan paritas
	// terhadap full-forward hanya bila checkParity=true (run tak terukur).
	generateKV := func(checkParity bool) (generated []int64, prefillMs float64, decodeMs []float64) {
		state, err := transformer.NewKVState(int(plan.Layers))
		if err != nil {
			t.Fatal(err)
		}
		defer func() {
			if cerr := state.Close(); cerr != nil {
				t.Fatalf("close KV state: %v", cerr)
			}
		}()
		sequence := append([]int64(nil), wantPromptIDs...)
		feed := append([]int64(nil), wantPromptIDs...)
		for step := 0; step < 4; step++ {
			start := time.Now()
			logits := forwardKVStep(t, loaded.Model, feed, state)
			elapsedMs := float64(time.Since(start)) / float64(time.Millisecond)
			id, topLogit := lastRowArgmax(logits, len(feed))
			if step == 0 {
				prefillMs = elapsedMs
				if id != 7042 {
					t.Fatalf("prefill first token = %d, want 7042", id)
				}
				if diff := math.Abs(float64(topLogit) - 15.965490341186523); diff > 0.05 {
					t.Fatalf("prefill top logit = %v, want ref within 0.05 (diff %v)", topLogit, diff)
				}
			} else {
				decodeMs = append(decodeMs, elapsedMs)
			}
			generated = append(generated, int64(id))
			if checkParity {
				full := forwardDecoderOnly(t, loaded.Model, sequence)
				fullID, _ := lastRowArgmax(full, len(sequence))
				if int64(fullID) != int64(id) {
					t.Fatalf("step %d parity: incremental token %d != full-forward token %d", step, id, fullID)
				}
				maxDiff := 0.0
				kvStart := (len(feed) - 1) * plan.VocabularySize
				fullStart := (len(sequence) - 1) * plan.VocabularySize
				for v := 0; v < plan.VocabularySize; v++ {
					if d := math.Abs(float64(logits[kvStart+v] - full[fullStart+v])); d > maxDiff {
						maxDiff = d
					}
				}
				t.Logf("T44KV parity step=%d max_abs_logit_diff_vs_full=%.6f", step, maxDiff)
				if maxDiff > 0.05 {
					t.Fatalf("step %d parity: max logit diff %v > 0.05", step, maxDiff)
				}
			}
			sequence = append(sequence, int64(id))
			feed = []int64{int64(id)}
		}
		if !reflect.DeepEqual(generated, wantGenerated) {
			t.Fatalf("generated = %v, want %v", generated, wantGenerated)
		}
		if state.Len() != int64(len(wantPromptIDs)+3) {
			t.Fatalf("KV state len = %d, want %d", state.Len(), len(wantPromptIDs)+3)
		}
		return generated, prefillMs, decodeMs
	}

	// Gerbang paritas + warmup (tidak dihitung), lalu tiga run terukur.
	_, _, _ = generateKV(true)
	const runs = 3
	prefillMsRuns := make([]float64, 0, runs)
	decodeMsRuns := make([]float64, 0, runs*3)
	for run := 0; run < runs; run++ {
		_, prefillMs, decodeMs := generateKV(false)
		prefillMsRuns = append(prefillMsRuns, prefillMs)
		decodeMsRuns = append(decodeMsRuns, decodeMs...)
	}
	medianMs := func(values []float64) float64 {
		sorted := append([]float64(nil), values...)
		sort.Float64s(sorted)
		return sorted[len(sorted)/2]
	}
	t.Logf("T44KV prefill_ms_runs=%v prefill_ms_median=%.1f decode_ms_runs=%v decode_ms_median=%.1f generated=%v",
		prefillMsRuns, medianMs(prefillMsRuns), decodeMsRuns, medianMs(decodeMsRuns), wantGenerated)
}

// forwardKVStep menjalankan satu langkah ForwardWithKV (prefill bila feed
// berisi prompt penuh, decode bila satu token) dengan tape baru per
// langkah, meniru pola produksi forwardBundleModelKV di src/inference:
// context borrowed-leaves sejak TASK_48 T48.4 memakai jalur cepat
// inferensi Linear/TokenEmbedding dan melepaskan registry komputasi
// context setelah langkah.
func forwardKVStep(t *testing.T, model *transformer.DecoderOnlyModel, feed []int64, state *transformer.KVState) []float32 {
	t.Helper()
	tape, err := nn.NewTape()
	if err != nil {
		t.Fatal(err)
	}
	defer tape.Close()
	ctx, err := nn.NewContextWithBorrowedLeaves(tape)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.ReleaseComputeRegistry()
	if err := nn.RegisterOperations(tape); err != nil {
		t.Fatal(err)
	}
	tokenTensor, err := tensor.From(feed, int64(1), int64(len(feed)))
	if err != nil {
		t.Fatal(err)
	}
	defer tokenTensor.Close()
	input, err := tape.NewVariable(tokenTensor, false)
	if err != nil {
		t.Fatal(err)
	}
	output, err := model.ForwardWithKV(ctx, input, state)
	if err != nil {
		t.Fatalf("ForwardWithKV: %v", err)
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
