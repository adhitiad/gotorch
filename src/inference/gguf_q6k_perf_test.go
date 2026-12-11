package inference

import (
	"context"
	"os"
	"runtime"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/observability"
	"github.com/adhitiad/gotorch/src/transformer"
)

// TestGGUFRealQ6KPerfEvidence adalah pengukuran performa T36.4 yang opt-in
// pada checkpoint Q6_K nyata terpin (audit T36.0 §5.4). Ia mengikuti pola
// TestT30RuntimePerfEvidence: fase parse/load dipisah dari prefill/decode,
// TTFT dan latensi antar-token dari callback stream, ringkasan stage dari
// tracer, dan RSS dari sampler proses yang sudah ada (t20_mem_*_test.go).
//
// Satu mode per invokasi proses agar packed dan dense terisolasi:
//   - GOTORCH_T36_Q6K_MODE=packed (default): LoadOptions.PackedWeights=true
//   - GOTORCH_T36_Q6K_MODE=dense: jalur dekuantisasi referensi
//
// Prompt dan jumlah token baru identik pada kedua mode. Tidak ada asersi
// waktu dinding; angka sesi dicatat di audit TASK_36 T36.4 dengan perintah
// dan lingkungan persis. Jalankan misalnya:
//
//	GOTORCH_T36_Q6K_PATH=<path.gguf> GOTORCH_T36_Q6K_MODE=packed go test ./src/inference/ -run TestGGUFRealQ6KPerfEvidence -v -count=1 -timeout 30m
func TestGGUFRealQ6KPerfEvidence(t *testing.T) {
	path := os.Getenv("GOTORCH_T36_Q6K_PATH")
	if path == "" {
		t.Skip("GOTORCH_T36_Q6K_PATH is not set; real Q6_K perf evidence is opt-in (T36.4)")
	}
	mode := os.Getenv("GOTORCH_T36_Q6K_MODE")
	if mode == "" {
		mode = "packed"
	}
	if mode != "packed" && mode != "dense" {
		t.Fatalf("GOTORCH_T36_Q6K_MODE = %q, want packed|dense", mode)
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("checkpoint not available at %s: %v", path, err)
	}
	if got := sha256FileHex(t, path); got != t36Q6KCheckpointSHA256 {
		t.Fatalf("checkpoint SHA256 = %s want pinned %s", got, t36Q6KCheckpointSHA256)
	}
	ctx := context.Background()
	t.Logf("PERFQ6K env mode=%s goos=%s goarch=%s goversion=%s gomaxprocs=%d numcpu=%d",
		mode, runtime.GOOS, runtime.GOARCH, runtime.Version(), runtime.GOMAXPROCS(0), runtime.NumCPU())

	// Sampler RSS puncak tersampel (50ms) selama parse+load+generate.
	stopSampler := make(chan struct{})
	var samplerWg sync.WaitGroup
	var peakRSS uint64
	samplerWg.Add(1)
	go func() {
		defer samplerWg.Done()
		tick := time.NewTicker(50 * time.Millisecond)
		defer tick.Stop()
		for {
			select {
			case <-stopSampler:
				return
			case <-tick.C:
				if rss, _ := sampleProcessMemory(); rss > peakRSS {
					peakRSS = rss
				}
			}
		}
	}()

	runtime.GC()
	rssBefore, _ := sampleProcessMemory()
	var memBefore runtime.MemStats
	runtime.ReadMemStats(&memBefore)

	parseStart := time.Now()
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		close(stopSampler)
		samplerWg.Wait()
		t.Fatalf("ParseGGUFFile: %v", err)
	}
	defer file.Close()
	t.Logf("PERFQ6K parse_ms=%.3f tensors=%d", float64(time.Since(parseStart))/float64(time.Millisecond), len(file.TensorNames()))

	tensorInfos := make([]TensorInfo, 0, len(file.TensorNames()))
	for _, name := range file.TensorNames() {
		info, ok := file.Tensor(name)
		if !ok {
			t.Fatalf("tensor %q not found", name)
		}
		dims := make([]int64, len(info.Dimensions))
		for i, d := range info.Dimensions {
			dims[i] = int64(d)
		}
		tensorInfos = append(tensorInfos, TensorInfo{Name: info.Name, DType: "F32", Dimensions: dims, ByteSize: info.ByteSize, QuantType: info.Type.String()})
	}

	loadRecorder, err := observability.NewMemoryRecorder(4096)
	if err != nil {
		t.Fatal(err)
	}
	loader, err := NewGGUFModelLoader(&ModelArtifact{Format: ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}, file, LoadOptions{
		DType:         "F32",
		PackedWeights: mode == "packed",
		Tracer:        observability.NewTracer(loadRecorder),
	})
	if err != nil {
		t.Fatal(err)
	}
	loadStart := time.Now()
	model, err := loader.Load(ctx)
	if err != nil {
		close(stopSampler)
		samplerWg.Wait()
		t.Fatalf("Load mode=%s: %v", mode, err)
	}
	loadDur := time.Since(loadStart)
	var memLoaded runtime.MemStats
	runtime.ReadMemStats(&memLoaded)
	rssLoaded, _ := sampleProcessMemory()
	t.Logf("PERFQ6K load_bind_ms=%.3f heap_alloc_delta_bytes=%d total_alloc_delta_bytes=%d rss_after_load=%d rss_delta_load=%d",
		float64(loadDur)/float64(time.Millisecond), int64(memLoaded.Alloc)-int64(memBefore.Alloc),
		int64(memLoaded.TotalAlloc-memBefore.TotalAlloc), rssLoaded, int64(rssLoaded)-int64(rssBefore))
	if s := observability.SummarizeSpans(loadRecorder.Snapshot()); s.Load != nil {
		t.Logf("PERFQ6K tracer_load count=%d total_ms=%.3f avg_ms=%.3f max_ms=%.3f",
			s.Load.Count, float64(s.Load.Total)/float64(time.Millisecond), float64(s.Load.Avg)/float64(time.Millisecond), float64(s.Load.Max)/float64(time.Millisecond))
	}

	// Bukti backend terpilih pada mode ini.
	gm, ok := model.(*ggufLoadedModel)
	if !ok {
		t.Fatalf("concrete model %T", model)
	}
	packedDowns, linearDowns := 0, 0
	for _, block := range gm.model.Blocks {
		swi, ok := block.FeedForwardModule.(*transformer.SwiGLU)
		if !ok {
			t.Fatalf("feed-forward block type %T", block.FeedForwardModule)
		}
		switch proj := swi.Down.(type) {
		case *nn.PackedLinear:
			if proj.PackedType() == compute.PackedGGMLQ6_K {
				packedDowns++
			}
		case *nn.Linear:
			linearDowns++
		}
	}
	t.Logf("PERFQ6K backend packedDownsQ6K=%d linearDowns=%d layers=%d", packedDowns, linearDowns, len(gm.model.Blocks))
	if mode == "packed" && packedDowns != 24 {
		t.Fatalf("mode packed: ffn_down Q6_K terikat %d want 24", packedDowns)
	}
	if mode == "dense" && (packedDowns != 0 || linearDowns != 24) {
		t.Fatalf("mode dense: packedDowns=%d linearDowns=%d want 0/24", packedDowns, linearDowns)
	}
	packedResident, packedCount, denseEquiv := sumPackedProjectorBytes(model)
	t.Logf("PERFQ6K resident packedProjectors=%d packedBytes=%d denseEquivBytes=%d", packedCount, packedResident, denseEquiv)

	tokenizer := model.Tokenizer()
	if tokenizer == nil {
		t.Fatal("checkpoint nyata harus mengikat tokenizer")
	}
	encStart := time.Now()
	enc, err := tokenizer.Encode(ctx, "The capital of France is")
	if err != nil {
		t.Fatalf("Encode prompt: %v", err)
	}
	promptIDs := enc.IDs()
	t.Logf("PERFQ6K prompt_ids=%v encode_ms=%.3f", promptIDs, float64(time.Since(encStart))/float64(time.Millisecond))

	recorder, err := observability.NewMemoryRecorder(8192)
	if err != nil {
		t.Fatal(err)
	}
	gen, err := NewGGUFGenerator(model, tokenizer, GGUFGeneratorOptions{
		Limits:   TextLimits{MaxBatchSize: 1, MaxPromptTokens: 512, MaxNewTokens: 8, MaxTotalTokens: 2048},
		Sampling: defaultSampling(),
		Tracer:   observability.NewTracer(recorder),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer gen.Close()

	runOnce := func() (ids []int64, ttft, total time.Duration, inters []time.Duration) {
		start := time.Now()
		var firstAt, lastAt time.Time
		results, err := gen.GenerateStreamIDs(ctx, promptIDs, func(r generation.GenerationResult) error {
			now := time.Now()
			if firstAt.IsZero() {
				firstAt = now
			} else {
				inters = append(inters, now.Sub(lastAt))
			}
			lastAt = now
			return nil
		})
		if err != nil {
			t.Fatalf("GenerateStreamIDs mode=%s: %v", mode, err)
		}
		if len(results) == 0 {
			t.Fatal("stream produced no tokens")
		}
		for _, r := range results {
			ids = append(ids, r.TokenID)
		}
		return ids, firstAt.Sub(start), time.Since(start), inters
	}

	// Warmup satu run penuh (tidak dihitung di statistik terukur).
	warmIDs, warmTTFT, warmTotal, _ := runOnce()
	t.Logf("PERFQ6K warmup ids=%v ttft_ms=%.3f total_ms=%.3f", warmIDs,
		float64(warmTTFT)/float64(time.Millisecond), float64(warmTotal)/float64(time.Millisecond))

	measuredRuns := 1
	if mode == "packed" {
		measuredRuns = 3
	}
	var ttfts, totals []time.Duration
	var allInters []time.Duration
	var lastIDs []int64
	for i := 0; i < measuredRuns; i++ {
		ids, ttft, total, inters := runOnce()
		ttfts = append(ttfts, ttft)
		totals = append(totals, total)
		allInters = append(allInters, inters...)
		lastIDs = ids
		text, derr := tokenizer.Decode(ctx, ids)
		if derr != nil {
			text = "<decode error: " + derr.Error() + ">"
		}
		t.Logf("PERFQ6K run=%d ids=%v text=%q ttft_ms=%.3f total_ms=%.3f", i, ids, text,
			float64(ttft)/float64(time.Millisecond), float64(total)/float64(time.Millisecond))
	}
	median := func(values []time.Duration) time.Duration {
		sorted := append([]time.Duration(nil), values...)
		sort.Slice(sorted, func(i, j int) bool { return sorted[i] < sorted[j] })
		return sorted[len(sorted)/2]
	}
	var interSum time.Duration
	for _, d := range allInters {
		interSum += d
	}
	meanInter := time.Duration(0)
	tokPerSec := 0.0
	if len(allInters) > 0 {
		meanInter = interSum / time.Duration(len(allInters))
		tokPerSec = 1000.0 / (float64(meanInter) / float64(time.Millisecond))
	}
	t.Logf("PERFQ6K measured runs=%d ttft_ms_median=%.3f total_ms_median=%.3f intertoken_count=%d intertoken_mean_ms=%.3f decode_tok_s=%.2f",
		measuredRuns, float64(median(ttfts))/float64(time.Millisecond), float64(median(totals))/float64(time.Millisecond),
		len(allInters), float64(meanInter)/float64(time.Millisecond), tokPerSec)

	summary := observability.SummarizeSpans(recorder.Snapshot())
	for _, st := range summary.Stages {
		t.Logf("PERFQ6K stage=%s count=%d total_ms=%.3f avg_ms=%.3f max_ms=%.3f", st.Stage, st.Count,
			float64(st.Total)/float64(time.Millisecond), float64(st.Avg)/float64(time.Millisecond), float64(st.Max)/float64(time.Millisecond))
	}
	if summary.TTFT != nil {
		t.Logf("PERFQ6K tracer_ttft_ms=%.3f", float64(*summary.TTFT)/float64(time.Millisecond))
	}
	if summary.InterTokenAvg != nil && summary.InterTokenMax != nil {
		t.Logf("PERFQ6K tracer_intertoken count=%d avg_ms=%.3f max_ms=%.3f tok_s=%.2f", summary.InterTokenCount,
			float64(*summary.InterTokenAvg)/float64(time.Millisecond), float64(*summary.InterTokenMax)/float64(time.Millisecond),
			1000.0/(float64(*summary.InterTokenAvg)/float64(time.Millisecond)))
	}

	if mode == "packed" {
		// Cek kualitas empat prompt terdefinisi (_contains_, bukan klaim
		// paritas token terhadap runtime eksternal).
		quality := []struct{ prompt, contains string }{
			{"The capital of France is", "paris"},
			{"Water is made of hydrogen and", "oxygen"},
			{"2 + 2 =", "4"},
			{"The first president of the United States was", "washington"},
		}
		for _, qp := range quality {
			res, err := gen.Generate(ctx, qp.prompt)
			if err != nil {
				t.Fatalf("quality generate %q: %v", qp.prompt, err)
			}
			t.Logf("PERFQ6K quality prompt=%q ids=%v text=%q", qp.prompt, res.GeneratedIDs, res.Text)
			if !strings.Contains(strings.ToLower(res.Text), qp.contains) {
				t.Fatalf("quality prompt %q: output %q does not contain %q", qp.prompt, res.Text, qp.contains)
			}
		}
	}

	var memAfter runtime.MemStats
	runtime.ReadMemStats(&memAfter)
	rssAfter, _ := sampleProcessMemory()
	t.Logf("PERFQ6K memory heap_alloc_after=%d total_alloc_delta_all=%d rss_after=%d rss_delta_all=%d lastIDs=%v",
		memAfter.Alloc, int64(memAfter.TotalAlloc-memBefore.TotalAlloc), rssAfter, int64(rssAfter)-int64(rssBefore), lastIDs)

	closeStart := time.Now()
	_ = gen.Close()
	if err := model.Close(ctx); err != nil {
		t.Fatalf("Close: %v", err)
	}
	t.Logf("PERFQ6K close_ms=%.3f", float64(time.Since(closeStart))/float64(time.Millisecond))

	close(stopSampler)
	samplerWg.Wait()
	maxSampled := peakRSS
	if rssAfter > maxSampled {
		maxSampled = rssAfter
	}
	if rssLoaded > maxSampled {
		maxSampled = rssLoaded
	}
	t.Logf("PERFQ6K rss_sampled_peak=%d rss_before=%d", maxSampled, rssBefore)
}
