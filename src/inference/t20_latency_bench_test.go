package inference

import (
	"context"
	"fmt"
	"runtime"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/generation"
)

// BenchmarkT20GenerateInterTokenLatency melengkapi baseline T20.0 dengan
// inter-token latency eksplisit dan sampel RSS/mapped bytes proses.
func BenchmarkT20GenerateInterTokenLatency(b *testing.B) {
	dir := benchWriteTextBundle(b, benchDimsT12_4)
	bundle, err := LoadTextModelBundle(context.Background(), dir, TextBundleOptions{
		TokenizerAlgorithm: "byte",
		Limits:             benchBundleLimits(),
	})
	if err != nil {
		b.Fatalf("LoadTextModelBundle: %v", err)
	}
	defer bundle.Close()
	gen := bundle.Generator
	ctx := context.Background()

	for _, promptChars := range []int{16, 64} {
		for _, newTokens := range []int{8, 16} {
			name := fmt.Sprintf("prompt-chars=%d/new-tokens=%d", promptChars, newTokens)
			b.Run(name, func(b *testing.B) {
				prompt := strings.Repeat("a", promptChars)
				var inter []time.Duration
				b.ReportAllocs()
				var before runtime.MemStats
				runtime.ReadMemStats(&before)
				rssBefore, mappedBefore := sampleProcessMemory()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					_, err := gen.GenerateStream(ctx, TextRequest{Prompt: prompt, MaxNewTokens: newTokens}, func(generation.GenerationResult) error {
						return nil
					})
					if err != nil {
						b.Fatal(err)
					}
					// Ukur inter-token dengan run terinstrumentasi terpisah agar callback tetap ringan.
					last := time.Time{}
					_, err = gen.GenerateStream(ctx, TextRequest{Prompt: prompt, MaxNewTokens: newTokens}, func(generation.GenerationResult) error {
						now := time.Now()
						if !last.IsZero() {
							inter = append(inter, now.Sub(last))
						}
						last = now
						return nil
					})
					if err != nil {
						b.Fatal(err)
					}
				}
				b.StopTimer()
				var after runtime.MemStats
				runtime.ReadMemStats(&after)
				rssAfter, mappedAfter := sampleProcessMemory()
				sort.Slice(inter, func(i, j int) bool { return inter[i] < inter[j] })
				pct := func(q float64) float64 {
					if len(inter) == 0 {
						return 0
					}
					idx := int(float64(len(inter)-1) * q)
					if idx < 0 {
						idx = 0
					}
					if idx >= len(inter) {
						idx = len(inter) - 1
					}
					return float64(inter[idx].Nanoseconds())
				}
				b.ReportMetric(pct(0.50), "inter-token-p50-ns")
				b.ReportMetric(pct(0.95), "inter-token-p95-ns")
				b.ReportMetric(pct(0.99), "inter-token-p99-ns")
				b.ReportMetric(float64(after.Sys), "runtime-sys-bytes")
				b.ReportMetric(float64(after.HeapInuse), "heap-inuse-bytes")
				b.ReportMetric(float64(rssAfter), "rss-bytes")
				b.ReportMetric(float64(mappedAfter), "mapped-private-bytes")
				if rssAfter >= rssBefore {
					b.ReportMetric(float64(rssAfter-rssBefore), "rss-delta-bytes")
				} else {
					b.ReportMetric(-float64(rssBefore-rssAfter), "rss-delta-bytes")
				}
				if mappedAfter >= mappedBefore {
					b.ReportMetric(float64(mappedAfter-mappedBefore), "mapped-private-delta-bytes")
				} else {
					b.ReportMetric(-float64(mappedBefore-mappedAfter), "mapped-private-delta-bytes")
				}
				_ = before
			})
		}
	}
}
