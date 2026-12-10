package inference

import (
	"context"
	"encoding/json"
	"os"
	"runtime"
	"sort"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/observability"
	"github.com/adhitiad/gotorch/src/storage"
)

// TestT30RuntimePerfEvidence adalah pengukuran runtime T30.5 yang opt-in
// (GOTORCH_T30_PERF=1): memisahkan parse, load/bind, prefill, decode,
// TTFT, latensi antar-token, queue wait scheduler, serialisasi hasil,
// perilaku prefix cache, dan delta memori pada fixture GGUF sintetis
// yang sama dengan benchmark T30.3. Tanpa env var test di-skip sehingga
// tidak ada assertion waktu dinding di jalur test wajib; angka sesi
// dicatat di audit TASK_30 §9 dengan host/command persis.
func TestT30RuntimePerfEvidence(t *testing.T) {
	if os.Getenv("GOTORCH_T30_PERF") == "" {
		t.Skip("opt-in: set GOTORCH_T30_PERF=1 to record T30.5 perf evidence")
	}
	ctx := context.Background()
	t.Logf("T30PERF env goos=%s goarch=%s goversion=%s gomaxprocs=%d numcpu=%d", runtime.GOOS, runtime.GOARCH, runtime.Version(), runtime.GOMAXPROCS(0), runtime.NumCPU())

	path := writeTempGGUF(t, buildBenchGGUF(t))
	var memBefore runtime.MemStats
	runtime.ReadMemStats(&memBefore)
	rssBefore, mappedBefore := sampleProcessMemory()
	storeBefore := storage.Stats()

	parseStart := time.Now()
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	parseDur := time.Since(parseStart)
	t.Logf("T30PERF parse_ms=%.3f tensors=%d", float64(parseDur)/float64(time.Millisecond), len(file.TensorNames()))

	loadRecorder, err := observability.NewMemoryRecorder(4096)
	if err != nil {
		t.Fatal(err)
	}
	art := artifactFromGGUFFile(t, file)
	loader, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32", Tracer: observability.NewTracer(loadRecorder)})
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
	var memLoaded runtime.MemStats
	runtime.ReadMemStats(&memLoaded)
	t.Logf("T30PERF load_bind_ms=%.3f heap_alloc_delta_bytes=%d heap_sys_delta_bytes=%d", float64(loadDur)/float64(time.Millisecond), int64(memLoaded.Alloc)-int64(memBefore.Alloc), int64(memLoaded.Sys)-int64(memBefore.Sys))
	if s := observability.SummarizeSpans(loadRecorder.Snapshot()); s.Load != nil {
		t.Logf("T30PERF tracer_load count=%d total_ms=%.3f avg_ms=%.3f max_ms=%.3f", s.Load.Count, float64(s.Load.Total)/float64(time.Millisecond), float64(s.Load.Avg)/float64(time.Millisecond), float64(s.Load.Max)/float64(time.Millisecond))
	}

	recorder, err := observability.NewMemoryRecorder(8192)
	if err != nil {
		t.Fatal(err)
	}
	gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:   TextLimits{MaxBatchSize: 1, MaxPromptTokens: 64, MaxNewTokens: 16, MaxTotalTokens: 128},
		Sampling: defaultSampling(),
		Tracer:   observability.NewTracer(recorder),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer gen.Close()

	prompt := make([]int64, 32)
	for i := range prompt {
		prompt[i] = int64((i * 7) % 64)
	}
	runOnce := func() (ttft, total time.Duration, last *TextResult) {
		start := time.Now()
		var firstAt time.Time
		var inter []time.Duration
		lastAt := start
		results, err := gen.GenerateStreamIDs(ctx, prompt, func(r generation.GenerationResult) error {
			now := time.Now()
			if firstAt.IsZero() {
				firstAt = now
			} else {
				inter = append(inter, now.Sub(lastAt))
			}
			lastAt = now
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
		if len(results) == 0 {
			t.Fatal("stream produced no tokens")
		}
		_ = inter
		return firstAt.Sub(start), time.Since(start), nil
	}
	runOnce() // warm-up (bind lazy/materialisasi pertama)

	const runs = 12
	ttfts := make([]time.Duration, 0, runs)
	totals := make([]time.Duration, 0, runs)
	for i := 0; i < runs; i++ {
		ttft, total, _ := runOnce()
		ttfts = append(ttfts, ttft)
		totals = append(totals, total)
	}
	sort.Slice(ttfts, func(i, j int) bool { return ttfts[i] < ttfts[j] })
	sort.Slice(totals, func(i, j int) bool { return totals[i] < totals[j] })
	pct := func(values []time.Duration, p float64) time.Duration {
		return values[int(p*float64(len(values)-1))]
	}
	var sumTotal time.Duration
	for _, d := range totals {
		sumTotal += d
	}
	meanTotal := sumTotal / runs
	summary := observability.SummarizeSpans(recorder.Snapshot())
	t.Logf("T30PERF ttft_ms p50=%.3f p95=%.3f", float64(pct(ttfts, 0.50))/float64(time.Millisecond), float64(pct(ttfts, 0.95))/float64(time.Millisecond))
	t.Logf("T30PERF total_ms mean=%.3f p50=%.3f p95=%.3f max=%.3f tokens_per_run=16 decode_tok_s=%.1f", float64(meanTotal)/float64(time.Millisecond), float64(pct(totals, 0.50))/float64(time.Millisecond), float64(pct(totals, 0.95))/float64(time.Millisecond), float64(totals[len(totals)-1])/float64(time.Millisecond), 16.0/meanTotal.Seconds())
	for _, st := range summary.Stages {
		t.Logf("T30PERF stage=%s count=%d total_ms=%.3f avg_ms=%.3f max_ms=%.3f", st.Stage, st.Count, float64(st.Total)/float64(time.Millisecond), float64(st.Avg)/float64(time.Millisecond), float64(st.Max)/float64(time.Millisecond))
	}
	if summary.TTFT != nil {
		t.Logf("T30PERF tracer_ttft_ms=%.3f", float64(*summary.TTFT)/float64(time.Millisecond))
	}
	if summary.InterTokenAvg != nil && summary.InterTokenMax != nil {
		t.Logf("T30PERF tracer_intertoken count=%d avg_ms=%.3f max_ms=%.3f tok_s=%.1f", summary.InterTokenCount, float64(*summary.InterTokenAvg)/float64(time.Millisecond), float64(*summary.InterTokenMax)/float64(time.Millisecond), 1000.0/(float64(*summary.InterTokenAvg)/float64(time.Millisecond)))
	}

	// Serialisasi hasil: marshal JSON TextResult terpisah dari generation.
	sampleResult, err := gen.GenerateIDs(ctx, prompt)
	if err != nil {
		t.Fatal(err)
	}
	serStart := time.Now()
	const serReps = 200
	totalBytes := 0
	for i := 0; i < serReps; i++ {
		data, err := json.Marshal(sampleResult)
		if err != nil {
			t.Fatal(err)
		}
		totalBytes += len(data)
	}
	t.Logf("T30PERF serialize_json_us_per_op=%.3f bytes_per_op=%d total=%s", float64(time.Since(serStart))/float64(serReps)/float64(time.Microsecond), totalBytes/serReps, time.Since(serStart))

	// Queue wait scheduler: satu worker, infer dicatat waktu mulainya.
	startTimes := make([]time.Time, 0, 8)
	submitTimes := make([]time.Time, 0, 8)
	wrapped := func(ctx context.Context, input any) (any, error) {
		startTimes = append(startTimes, time.Now())
		return gen.InferFunc()(ctx, input)
	}
	sched, err := NewRequestScheduler(SchedulerConfig{Workers: 1, QueueSize: 32}, wrapped)
	if err != nil {
		t.Fatal(err)
	}
	if err := sched.Start(ctx); err != nil {
		t.Fatal(err)
	}
	resultChans := make([]<-chan *Result, 0, 8)
	for i := 0; i < 8; i++ {
		submitTimes = append(submitTimes, time.Now())
		ch, err := sched.SubmitRequest(ctx, prompt, RequestMeta{ModelKey: "bench", Cost: CostEstimate{PromptTokens: 32, MaxNewTokens: 16, TotalTokens: 48}})
		if err != nil {
			t.Fatal(err)
		}
		resultChans = append(resultChans, ch)
	}
	for _, ch := range resultChans {
		res := <-ch
		if res.Err != nil {
			t.Fatal(res.Err)
		}
	}
	if err := sched.Close(); err != nil {
		t.Fatal(err)
	}
	var queueTotal time.Duration
	var queueMax time.Duration
	for i := 1; i < len(startTimes) && i < len(submitTimes); i++ {
		wait := startTimes[i].Sub(submitTimes[i])
		queueTotal += wait
		if wait > queueMax {
			queueMax = wait
		}
	}
	t.Logf("T30PERF queue_wait count=%d mean_ms=%.3f max_ms=%.3f", len(startTimes)-1, float64(queueTotal/time.Duration(maxInt(len(startTimes)-1, 1)))/float64(time.Millisecond), float64(queueMax)/float64(time.Millisecond))

	// Cache perilaku: prefix hit (sufiks saja yang di-prefill di run kedua
	// untuk prompt lebih panjang), eviksi entri tertua pada MaxEntries=1,
	// dan statistik lease allocator blok.
	alloc := generation.NewKVBlockAllocator(generation.KVBlockConfig{BlockTokens: 16, MaxBlocks: 4096}, nil)
	defer alloc.Close()
	pcache := generation.NewPrefixCache(generation.PrefixCacheConfig{MaxEntries: 1, RequireSemanticKey: true})
	defer pcache.Close()
	genC, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
		Limits:         TextLimits{MaxBatchSize: 1, MaxPromptTokens: 64, MaxNewTokens: 16, MaxTotalTokens: 128},
		Sampling:       defaultSampling(),
		BlockAllocator: alloc,
		PrefixCache:    pcache,
		PrefixCacheKey: testPrefixKey("bench-rev", ""),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer genC.Close()
	shortPrompt := prompt[:16]
	longPrompt := append(append([]int64(nil), shortPrompt...), prompt[16:24]...)
	if _, err := genC.GenerateIDs(ctx, shortPrompt); err != nil {
		t.Fatal(err)
	}
	entries, toks := pcache.Stats()
	t.Logf("T30PERF prefix_after_short entries=%d tokens=%d", entries, toks)
	coldStart := time.Now()
	if _, err := gen.GenerateIDs(ctx, longPrompt); err != nil {
		t.Fatal(err)
	}
	coldLong := time.Since(coldStart)
	warmStart := time.Now()
	if _, err := genC.GenerateIDs(ctx, longPrompt); err != nil {
		t.Fatal(err)
	}
	warmLong := time.Since(warmStart)
	leased, pooled, _ := alloc.TensorBlockStats()
	t.Logf("T30PERF prefix_long cold_ms=%.3f warm_ms=%.3f block_leased=%d block_pooled=%d", float64(coldLong)/float64(time.Millisecond), float64(warmLong)/float64(time.Millisecond), leased, pooled)
	otherPrompt := make([]int64, 16)
	for i := range otherPrompt {
		otherPrompt[i] = int64((i*13 + 5) % 64)
	}
	if _, err := genC.GenerateIDs(ctx, otherPrompt); err != nil {
		t.Fatal(err)
	}
	entries, toks = pcache.Stats()
	t.Logf("T30PERF prefix_after_evict entries=%d tokens=%d (MaxEntries=1)", entries, toks)

	var memAfter runtime.MemStats
	runtime.ReadMemStats(&memAfter)
	rssAfter, mappedAfter := sampleProcessMemory()
	storeAfter := storage.Stats()
	t.Logf("T30PERF memory heap_alloc_delta_bytes=%d heap_sys_delta_bytes=%d rss_delta_bytes=%d mapped_private_delta_bytes=%d storage_mapped_delta_bytes=%d", int64(memAfter.Alloc)-int64(memBefore.Alloc), int64(memAfter.Sys)-int64(memBefore.Sys), int64(rssAfter)-int64(rssBefore), int64(mappedAfter)-int64(mappedBefore), int64(storeAfter.MappedBytes)-int64(storeBefore.MappedBytes))
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
