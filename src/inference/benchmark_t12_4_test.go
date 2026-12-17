package inference

import (
	"context"
	"fmt"
	"runtime"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/transformer"
)

// benchPeakHeapBytes menyampling runtime.ReadMemStats().HeapInuse selama
// benchmark dan melaporkannya sebagai metrik peak-heap-bytes (heap global
// proses; hanya comparable dalam run/lingkungan yang sama).
func benchPeakHeapBytes(b *testing.B) (sample func(), report func()) {
	b.Helper()
	var peak uint64
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	peak = ms.HeapInuse
	sample = func() {
		runtime.ReadMemStats(&ms)
		if ms.HeapInuse > peak {
			peak = ms.HeapInuse
		}
	}
	report = func() { b.ReportMetric(float64(peak), "peak-heap-bytes") }
	return sample, report
}

// benchPercentileNs menghitung persentil nearest-rank dari durasi sampel.
func benchPercentileNs(durations []time.Duration, percentile float64) float64 {
	if len(durations) == 0 {
		return 0
	}
	sorted := append([]time.Duration(nil), durations...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i] < sorted[j] })
	rank := int(percentile/100*float64(len(sorted)) + 0.999999)
	if rank < 1 {
		rank = 1
	}
	if rank > len(sorted) {
		rank = len(sorted)
	}
	return float64(sorted[rank-1].Nanoseconds())
}

// benchBundleDims adalah konfigurasi model bundle benchmark: cukup besar
// untuk membuat biaya forward terukur, cukup kecil agar generasi
// selesai dalam waktu wajar.
type benchBundleDims struct {
	modelDim      int64
	intermediate  int64
	layers        int64
	queryHeads    int64
	keyValueHeads int64
	headDim       int64
	maxSeq        int64
}

var benchDimsT12_4 = benchBundleDims{
	modelDim: 32, intermediate: 64, layers: 2,
	queryHeads: 4, keyValueHeads: 2, headDim: 8, maxSeq: 512,
}

// benchWriteTextBundle menulis bundle teks deterministik (seed bobot
// tetap) ke direktori temp benchmark, mengikuti pola fixture
// writeTextBundle pada test yang sudah ada.
func benchWriteTextBundle(b *testing.B, dims benchBundleDims) string {
	b.Helper()
	architecture, err := interop.ValidateHuggingFaceArchitecture("llama", "LlamaForCausalLM", dtype.Float32)
	if err != nil {
		b.Fatalf("ValidateHuggingFaceArchitecture: %v", err)
	}
	plan := &interop.HuggingFacePlan{
		Architecture:          architecture,
		DType:                 dtype.Float32,
		VocabularySize:        263,
		ModelDim:              int(dims.modelDim),
		HiddenDim:             int(dims.intermediate),
		QueryHeads:            int(dims.queryHeads),
		KeyValueHeads:         int(dims.keyValueHeads),
		HeadDim:               int(dims.headDim),
		Layers:                int(dims.layers),
		MaxPositionEmbeddings: int(dims.maxSeq),
		RoPETheta:             10000,
		EOS:                   []int64{1},
		DoSample:              false,
		SamplingConfig:        generation.SamplingConfig{Temperature: 1, RepetitionPenalty: 1, Seed: 42},
		MaxNewTokens:          64,
		NumReturnSequences:    1,
	}
	descriptor, ok := transformer.LookupArchitecture("decoder-only", 0)
	if !ok {
		b.Fatal("decoder-only descriptor missing")
	}
	model, err := transformer.NewDecoderOnlyModel("bench-bundle", descriptor, transformer.ModelConfig{
		VocabularySize:  263,
		HiddenDim:       dims.modelDim,
		Layers:          dims.layers,
		QueryHeads:      dims.queryHeads,
		KeyValueHeads:   dims.keyValueHeads,
		IntermediateDim: dims.intermediate,
		MaxSeqLen:       dims.maxSeq,
		RoPETheta:       10000,
		DType:           dtype.Float32,
		RNG:             nn.NewRNG(1),
	})
	if err != nil {
		b.Fatalf("NewDecoderOnlyModel: %v", err)
	}
	dir := b.TempDir() + "/bundle"
	if _, err := interop.ExportDecoderOnlyModel(plan, model, dir, interop.ExportOptions{Revision: "bench-rev"}); err != nil {
		b.Fatal(err)
	}
	_ = model.Close()
	return dir
}

func benchBundleLimits() TextLimits {
	return TextLimits{MaxBatchSize: 1, MaxPromptTokens: 1024, MaxNewTokens: 64, MaxTotalTokens: 2048}
}

// BenchmarkTextBundleLoad mengukur biaya model load end-to-end dari
// artefak bundle yang didukung (manifest+plan+tokenizer+bobot ketat),
// dengan dan tanpa kuantisasi weight-only pasca-load. Close berada di
// luar timer agar yang terukur adalah load itu sendiri.
func BenchmarkTextBundleLoad(b *testing.B) {
	dir := benchWriteTextBundle(b, benchDimsT12_4)
	ctx := context.Background()
	for _, tc := range []struct {
		name     string
		quantize *transformer.QuantizedLinearConfig
	}{
		{"quantize=none", nil},
		{"quantize=int8", &transformer.QuantizedLinearConfig{Format: transformer.QuantizedFormatInt8}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			opts := TextBundleOptions{
				TokenizerAlgorithm: data.TokenizerAlgorithmByte,
				Limits:             benchBundleLimits(),
				Quantize:           tc.quantize,
			}
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				bundle, err := LoadTextModelBundle(ctx, dir, opts)
				if err != nil {
					b.Fatalf("LoadTextModelBundle: %v", err)
				}
				samplePeak()
				b.StopTimer()
				_ = bundle.Close()
				b.StartTimer()
			}
			reportPeak()
		})
	}
}

// BenchmarkTextGenerateLatency mengukur latensi generasi bundle secara
// per-request: total waktu GenerateStream dan time-to-first-token (emit
// pertama), dilaporkan sebagai persentil p50/p95/p99 atas sampel generasi
// nyata. Satu operasi benchmark adalah K generasi agar distribusi sampel
// selalu tersedia walau Go calibration memilih N=1. Jalur bundle kini
// inkremental berstate KV (T30.1): angka decode di sini adalah biaya
// langkah cached decode tambah mirror state ke generation cache.
func BenchmarkTextGenerateLatency(b *testing.B) {
	dir := benchWriteTextBundle(b, benchDimsT12_4)
	bundle, err := LoadTextModelBundle(context.Background(), dir, TextBundleOptions{
		TokenizerAlgorithm: data.TokenizerAlgorithmByte,
		Limits:             benchBundleLimits(),
	})
	if err != nil {
		b.Fatalf("LoadTextModelBundle: %v", err)
	}
	defer bundle.Close()
	gen := bundle.Generator
	ctx := context.Background()

	generateOnce := func(prompt string, maxNew int) (time.Duration, time.Duration, int, error) {
		start := time.Now()
		var firstAt time.Duration
		seenFirst := false
		res, err := gen.GenerateStream(ctx, TextRequest{Prompt: prompt, MaxNewTokens: maxNew}, func(generation.GenerationResult) error {
			if !seenFirst {
				firstAt = time.Since(start)
				seenFirst = true
			}
			return nil
		})
		if err != nil {
			return 0, 0, 0, err
		}
		return time.Since(start), firstAt, len(res.GeneratedIDs), nil
	}

	for _, promptChars := range []int{16, 64, 256} {
		for _, newTokens := range []int{8, 16} {
			b.Run(fmt.Sprintf("prompt-chars=%d/new-tokens=%d", promptChars, newTokens), func(b *testing.B) {
				prompt := strings.Repeat("a", promptChars)
				if _, _, n, err := generateOnce(prompt, newTokens); err != nil || n == 0 {
					b.Fatalf("verification generate: n=%d err=%v", n, err)
				}
				const perOp = 10
				var totals, ttfts []time.Duration
				generated := 0
				b.ReportAllocs()
				samplePeak, reportPeak := benchPeakHeapBytes(b)
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					for k := 0; k < perOp; k++ {
						total, ttft, n, err := generateOnce(prompt, newTokens)
						if err != nil {
							b.Fatal(err)
						}
						totals = append(totals, total)
						ttfts = append(ttfts, ttft)
						generated += n
					}
					samplePeak()
				}
				b.ReportMetric(benchPercentileNs(totals, 50), "p50-ns")
				b.ReportMetric(benchPercentileNs(totals, 95), "p95-ns")
				b.ReportMetric(benchPercentileNs(totals, 99), "p99-ns")
				b.ReportMetric(benchPercentileNs(ttfts, 50), "ttft-p50-ns")
				b.ReportMetric(benchPercentileNs(ttfts, 95), "ttft-p95-ns")
				if elapsed := b.Elapsed().Seconds(); elapsed > 0 {
					b.ReportMetric(float64(generated)/elapsed, "tokens/s")
				}
				reportPeak()
			})
		}
	}
}

// benchSchedRequest adalah input scheduler benchmark: service duration
// dicatat InferFunc ke slot yang sama agar pemanggil dapat memisahkan
// waktu antre dari waktu eksekusi per request.
type benchSchedRequest struct {
	prompt  string
	service time.Duration
}

// BenchmarkRequestSchedulerQueueLatency mengukur dekomposisi latensi
// serving melewati RequestScheduler: waktu antre (total dikurangi service)
// vs waktu service di dalam InferFunc, sebagai persentil atas satu gelombang
// submission konkuren. InferFunc membungkus TextGenerator yang sama,
// yang menserialisasi panggilan Generate lewat mutex internalnya, sehingga
// worker scheduler tambahan tidak dapat memparalelkan service pada satu
// bundle; angka antre/service memperlihatkan efek itu apa adanya.
func BenchmarkRequestSchedulerQueueLatency(b *testing.B) {
	dir := benchWriteTextBundle(b, benchDimsT12_4)
	bundle, err := LoadTextModelBundle(context.Background(), dir, TextBundleOptions{
		TokenizerAlgorithm: data.TokenizerAlgorithmByte,
		Limits:             benchBundleLimits(),
	})
	if err != nil {
		b.Fatalf("LoadTextModelBundle: %v", err)
	}
	defer bundle.Close()
	gen := bundle.Generator
	ctx := context.Background()
	prompt := strings.Repeat("a", 8)

	infer := func(callCtx context.Context, input any) (any, error) {
		req := input.(*benchSchedRequest)
		started := time.Now()
		res, err := gen.Generate(callCtx, TextRequest{Prompt: prompt, MaxNewTokens: 2})
		req.service = time.Since(started)
		return res, err
	}

	for _, submitters := range []int{1, 2, 4, 8, 16} {
		for _, workers := range []int{1, 2, 4} {
			b.Run(fmt.Sprintf("workers=%d/submitters=%d", workers, submitters), func(b *testing.B) {
				scheduler, err := NewRequestScheduler(SchedulerConfig{Workers: workers, QueueSize: 256}, infer)
				if err != nil {
					b.Fatal(err)
				}
				if err := scheduler.Start(ctx); err != nil {
					b.Fatal(err)
				}
				defer func() { _ = scheduler.Stop() }()

				runWave := func(record bool) ([]time.Duration, []time.Duration) {
					var totals, queues []time.Duration
					var mu sync.Mutex
					var wg sync.WaitGroup
					release := make(chan struct{})
					for s := 0; s < submitters; s++ {
						wg.Add(1)
						go func() {
							defer wg.Done()
							<-release
							req := &benchSchedRequest{prompt: prompt}
							submittedAt := time.Now()
							resultCh, err := scheduler.Submit(ctx, req)
							if err != nil {
								b.Errorf("Submit: %v", err)
								return
							}
							res := <-resultCh
							if res.Err != nil {
								b.Errorf("scheduler result: %v", res.Err)
								return
							}
							if record {
								total := time.Since(submittedAt)
								queueWait := total - req.service
								if queueWait < 0 {
									queueWait = 0
								}
								mu.Lock()
								totals = append(totals, total)
								queues = append(queues, queueWait)
								mu.Unlock()
							}
						}()
					}
					close(release)
					wg.Wait()
					return totals, queues
				}
				// Satu gelombang tak-tertimed sebagai verifikasi jalur.
				runWave(false)

				b.ReportAllocs()
				samplePeak, reportPeak := benchPeakHeapBytes(b)
				b.ResetTimer()
				var totals, queues []time.Duration
				for i := 0; i < b.N; i++ {
					t, q := runWave(true)
					totals = append(totals, t...)
					queues = append(queues, q...)
					samplePeak()
				}
				b.ReportMetric(benchPercentileNs(queues, 50), "queue-p50-ns")
				b.ReportMetric(benchPercentileNs(queues, 95), "queue-p95-ns")
				b.ReportMetric(benchPercentileNs(totals, 50), "total-p50-ns")
				b.ReportMetric(benchPercentileNs(totals, 95), "total-p95-ns")
				b.ReportMetric(float64(workers), "workers")
				reportPeak()
				if stats := scheduler.Stats(); stats.RequestsRejected > 0 {
					b.Fatalf("scheduler rejected %d requests", stats.RequestsRejected)
				}
			})
		}
	}
}
