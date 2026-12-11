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
)

// TestSmolLM2PinnedInferenceTimingT37 adalah harness timing inferensi
// SmolLM2 terpin untuk TASK_37 T37.2. Harness ini env-gated seperti
// kualifikasi T32.5 (GOTORCH_SMOLLM2_CHECKPOINT_DIR wajib terpin dan
// digest diverifikasi sebelum load), mengukur waktu dinding load,
// fase-fase load (metrik T32.4), forward prompt pertama, dan langkah
// greedy (full-forward seperti jalur HF Go), dengan gerbang correctness
// yang sama: token pertama 7042 dengan logit dalam 0.05 dari referensi
// 15.965490341186523 dan empat token greedy [7042 30 7042 314].
// Hasil dicetak sebagai log T37SMOL; angka ini hanya publishable dari
// tree bersih (lihat audit TASK_37_PERFORMANCE_T37.2.md).
func TestSmolLM2PinnedInferenceTimingT37(t *testing.T) {
	dir := os.Getenv("GOTORCH_SMOLLM2_CHECKPOINT_DIR")
	if dir == "" {
		t.Skip("GOTORCH_SMOLLM2_CHECKPOINT_DIR not set; pinned SmolLM2 timing skipped")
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
	var heapAfter uint64
	var mem runtime.MemStats
	runtime.ReadMemStats(&mem)
	heapAfter = mem.HeapAlloc
	t.Logf("T37SMOL load_wall_ms=%.1f gomaxprocs=%d heap_alloc_after_load=%d summary_params=%d summary_tensors=%d",
		loadWallMs, runtime.GOMAXPROCS(0), heapAfter, loaded.Summary.ParameterCount, loaded.Summary.TensorCount)
	if loaded.Report.Metrics != nil {
		for _, phase := range loaded.Report.Metrics.Phases {
			t.Logf("T37SMOL phase=%s duration_ms=%.3f", phase.Phase, float64(phase.DurationNanos)/1e6)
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
	wantGenerated := []int64{7042, 30, 7042, 314}

	// Warmup (tidak dihitung) lalu tiga run terukur.
	_ = forwardDecoderOnly(t, loaded.Model, wantPromptIDs)
	const runs = 3
	ttftMs := make([]float64, 0, runs)
	genStepMs := make([]float64, 0, runs*3)
	for run := 0; run < runs; run++ {
		sequence := append([]int64(nil), wantPromptIDs...)
		var generated []int64
		for step := 0; step < 4; step++ {
			start := time.Now()
			logits := forwardDecoderOnly(t, loaded.Model, sequence)
			elapsedMs := float64(time.Since(start)) / float64(time.Millisecond)
			id, topLogit := argmaxLast(logits, len(sequence))
			if step == 0 {
				ttftMs = append(ttftMs, elapsedMs)
				if id != 7042 {
					t.Fatalf("run %d first token = %d, want 7042", run, id)
				}
				if diff := math.Abs(float64(topLogit) - 15.965490341186523); diff > 0.05 {
					t.Fatalf("run %d top logit = %v, want ref within 0.05 (diff %v)", run, topLogit, diff)
				}
			} else {
				genStepMs = append(genStepMs, elapsedMs)
			}
			generated = append(generated, int64(id))
			sequence = append(sequence, int64(id))
		}
		if !reflect.DeepEqual(generated, wantGenerated) {
			t.Fatalf("run %d generated = %v, want %v", run, generated, wantGenerated)
		}
	}
	medianMs := func(values []float64) float64 {
		sorted := append([]float64(nil), values...)
		sort.Float64s(sorted)
		return sorted[len(sorted)/2]
	}
	t.Logf("T37SMOL ttft_ms_runs=%v ttft_ms_median=%.1f gen_step_ms_runs=%v gen_step_ms_median=%.1f generated=%v",
		ttftMs, medianMs(ttftMs), genStepMs, medianMs(genStepMs), wantGenerated)
}
