package inference

import (
	"context"
	"os"
	"runtime"
	"sort"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/storage"
)

// TestP22QualificationPerfEvidence adalah pengukuran kualifikasi P22-006
// yang opt-in (GOTORCH_P22_PERF=1): TTFT, throughput decode, persentil
// latensi total, delta heap MemStats, mapped bytes storage, dan RSS
// best-effort untuk model GGUF fixture T18 yang sama dengan suite
// integrasi. Tanpa env var test di-skip sehingga tidak ada assertion
// waktu dinding di jalur test wajib. Angka sesi dicatat di audit P22.
func TestP22QualificationPerfEvidence(t *testing.T) {
	if os.Getenv("GOTORCH_P22_PERF") == "" {
		t.Skip("opt-in: set GOTORCH_P22_PERF=1 to record P22-006 perf evidence")
	}
	ctx := context.Background()
	path := writeTempGGUF(t, buildT18GGUFWithTokenizer(t))

	var beforeMem runtime.MemStats
	runtime.ReadMemStats(&beforeMem)
	beforeStats := storage.Stats()

	file, residency, err := interop.ParseGGUFFileReadOnly(ctx, path, interop.DefaultGGUFLimits(), true)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		_ = file.Close()
		_ = residency.Close()
	}()
	art := artifactFromGGUFFile(t, file)
	loader, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32"})
	if err != nil {
		t.Fatal(err)
	}
	loadStart := time.Now()
	model, err := loader.Load(ctx)
	if err != nil {
		t.Fatal(err)
	}
	loadDur := time.Since(loadStart)
	defer func() { _ = model.Close(ctx) }()

	loadedStats := storage.Stats()
	var loadedMem runtime.MemStats
	runtime.ReadMemStats(&loadedMem)

	gen, err := NewGGUFGenerator(model, model.Tokenizer(), GGUFGeneratorOptions{
		Sampling:     defaultSampling(),
		MaxNewTokens: 4,
		Limits: TextLimits{
			MaxPromptTokens: 8,
			MaxNewTokens:    4,
			MaxTotalTokens:  8,
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	runOnce := func() (ttft, total time.Duration, tokens int) {
		start := time.Now()
		var firstAt time.Time
		results, err := gen.GenerateStreamIDs(ctx, []int64{1, 2}, func(generation.GenerationResult) error {
			if firstAt.IsZero() {
				firstAt = time.Now()
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
		total = time.Since(start)
		if firstAt.IsZero() {
			t.Fatal("stream produced no tokens")
		}
		return firstAt.Sub(start), total, len(results)
	}

	// Satu warm-up yang tidak ikut dihitung (bind lazy/materialisasi).
	runOnce()

	const runs = 20
	ttfts := make([]time.Duration, 0, runs)
	totals := make([]time.Duration, 0, runs)
	totalTokens := 0
	for i := 0; i < runs; i++ {
		ttft, total, tokens := runOnce()
		ttfts = append(ttfts, ttft)
		totals = append(totals, total)
		totalTokens += tokens
	}
	sort.Slice(ttfts, func(i, j int) bool { return ttfts[i] < ttfts[j] })
	sort.Slice(totals, func(i, j int) bool { return totals[i] < totals[j] })
	pct := func(values []time.Duration, p float64) time.Duration {
		return values[int(p/100*float64(len(values)-1))]
	}
	decodeTime := totals[len(totals)-1] // untuk log throughput kasar per run terakhir tidak dipakai; mean di bawah
	_ = decodeTime
	var sumTotal time.Duration
	for _, d := range totals {
		sumTotal += d
	}
	meanTotal := sumTotal / time.Duration(runs)
	tokensPerRun := float64(totalTokens) / float64(runs)
	throughput := tokensPerRun / meanTotal.Seconds()

	mappedDelta := loadedStats.MappedBytes - beforeStats.MappedBytes
	mappingsDelta := loadedStats.OpenMappings - beforeStats.OpenMappings
	resident, residentErr := storage.ResidentBytes()

	t.Logf("load_duration=%s", loadDur)
	t.Logf("ttft_ms p50=%.3f p95=%.3f", float64(pct(ttfts, 50))/float64(time.Millisecond), float64(pct(ttfts, 95))/float64(time.Millisecond))
	t.Logf("total_latency_ms mean=%.3f p50=%.3f p95=%.3f max=%.3f", float64(meanTotal)/float64(time.Millisecond), float64(pct(totals, 50))/float64(time.Millisecond), float64(pct(totals, 95))/float64(time.Millisecond), float64(totals[len(totals)-1])/float64(time.Millisecond))
	t.Logf("tokens_per_run=%.1f decode_throughput_tokens_per_sec=%.1f", tokensPerRun, throughput)
	t.Logf("heap_alloc_delta_bytes=%d sys_delta_bytes=%d", int64(loadedMem.Alloc)-int64(beforeMem.Alloc), int64(loadedMem.Sys)-int64(beforeMem.Sys))
	t.Logf("mapped_bytes_delta=%d open_mappings_delta=%d", mappedDelta, mappingsDelta)
	if residentErr != nil {
		t.Logf("resident_bytes=unavailable (%v)", residentErr)
	} else {
		t.Logf("resident_bytes=%d", resident)
	}
}
