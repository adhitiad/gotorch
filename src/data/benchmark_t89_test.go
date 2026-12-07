package data

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"strings"
	"testing"
	"time"
)

func BenchmarkJSONLRecordsPerSec(b *testing.B) {
	var buf bytes.Buffer
	for i := 0; i < 1024; i++ {
		fmt.Fprintf(&buf, "{\"id\":%d,\"text\":\"record-%d\",\"value\":%d}\n", i, i, i)
	}
	payload := buf.Bytes()
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	start := time.Now()
	var records int64
	for i := 0; i < b.N; i++ {
		src := NewJSONLSourceFromReader(bytes.NewReader(payload))
		for {
			_, err := src.Next(context.Background())
			if errors.Is(err, io.EOF) {
				break
			}
			if err != nil {
				b.Fatalf("Next: %v", err)
			}
			records++
		}
		_ = src.Close()
		samplePeak()
	}
	elapsed := time.Since(start).Seconds()
	if elapsed > 0 {
		b.ReportMetric(float64(records)/elapsed, "records/sec")
	}
	b.SetBytes(int64(len(payload)))
	reportPeak()
}

func BenchmarkTokenizerTokensPerSec(b *testing.B) {
	tok := NewByteTokenizer()
	text := strings.Repeat("GoTorch data pipeline benchmark. ", 8)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	start := time.Now()
	var tokens int64
	for i := 0; i < b.N; i++ {
		res, err := TokenizeText(context.Background(), tok, text)
		if err != nil {
			b.Fatalf("TokenizeText: %v", err)
		}
		tokens += int64(len(res.TokenIDs))
		b.SetBytes(int64(len(text)))
		samplePeak()
	}
	elapsed := time.Since(start).Seconds()
	if elapsed > 0 {
		b.ReportMetric(float64(tokens)/elapsed, "tokens/sec")
	}
	reportPeak()
}

func BenchmarkTransformThroughput(b *testing.B) {
	required, err := RequireFields("id")
	if err != nil {
		b.Fatalf("RequireFields: %v", err)
	}
	chain, err := NewTransformChain(required, appendTransform{token: "x"}, appendTransform{token: "y"})
	if err != nil {
		b.Fatalf("NewTransformChain: %v", err)
	}
	samples := make([]Sample, 256)
	for i := range samples {
		s, err := NewSample(map[string]any{"id": int64(i), "trace": ""})
		if err != nil {
			b.Fatalf("NewSample: %v", err)
		}
		samples[i] = s
	}
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	start := time.Now()
	var n int64
	for i := 0; i < b.N; i++ {
		out, err := TransformBatch(context.Background(), samples, chain, 4)
		if err != nil {
			b.Fatalf("TransformBatch: %v", err)
		}
		n += int64(len(out))
		samplePeak()
	}
	elapsed := time.Since(start).Seconds()
	if elapsed > 0 {
		b.ReportMetric(float64(n)/elapsed, "transforms/sec")
	}
	b.SetBytes(int64(len(samples)))
	reportPeak()
}

func BenchmarkBoundedMemoryCacheHitRate(b *testing.B) {
	cache, err := NewBoundedMemoryCache[int64](CacheOptions{MaxEntries: 128}, nil)
	if err != nil {
		b.Fatalf("NewBoundedMemoryCache: %v", err)
	}
	ctx := context.Background()
	for i := 0; i < 128; i++ {
		if err := cache.Put(ctx, fmt.Sprintf("k-%d", i), int64(i)); err != nil {
			b.Fatalf("Put: %v", err)
		}
	}
	var hits, total int64
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		key := fmt.Sprintf("k-%d", i%256) // 50% hit pattern
		_, ok, err := cache.Get(ctx, key)
		if err != nil {
			b.Fatalf("Get: %v", err)
		}
		total++
		if ok {
			hits++
		}
		samplePeak()
	}
	if total > 0 {
		b.ReportMetric(float64(hits)/float64(total), "cache-hit-rate")
	}
	reportPeak()
}

func BenchmarkDataLoaderWorkerScaling(b *testing.B) {
	for _, workers := range []int{1, 2, 4} {
		workers := workers
		b.Run(fmt.Sprintf("workers=%d", workers), func(b *testing.B) {
			dataset := benchDataset(2048)
			sampler := fixedSampler{indices: make([]int64, 2048)}
			for index := range sampler.indices {
				sampler.indices[index] = int64(index)
			}
			batcher, err := NewBatcher(32, KeepLast, DefaultCollate)
			if err != nil {
				b.Fatalf("NewBatcher: %v", err)
			}
			loader, err := NewDataLoader(batcher, dataset, sampler, workers, workers*2)
			if err != nil {
				b.Fatalf("NewDataLoader: %v", err)
			}
			b.ReportMetric(float64(workers*2), "queue-depth")
			b.ReportAllocs()
			samplePeak, reportPeak := benchPeakHeapBytes(b)
			b.ResetTimer()
			start := time.Now()
			var samples int64
			for i := 0; i < b.N; i++ {
				it, err := loader.Iterate(context.Background())
				if err != nil {
					b.Fatalf("Iterate: %v", err)
				}
				for {
					batch, err := it.Next(context.Background())
					if errors.Is(err, io.EOF) {
						break
					}
					if err != nil {
						_ = it.Close()
						b.Fatalf("Next: %v", err)
					}
					samples += int64(batch.Len())
				}
				if err := it.Close(); err != nil {
					b.Fatalf("Close: %v", err)
				}
				samplePeak()
			}
			elapsed := time.Since(start).Seconds()
			if elapsed > 0 {
				b.ReportMetric(float64(samples)/elapsed, "samples/sec")
			}
			reportPeak()
		})
	}
}

func BenchmarkDataLoaderWaitTime(b *testing.B) {
	dataset := benchDataset(1024)
	sampler := fixedSampler{indices: make([]int64, 1024)}
	for index := range sampler.indices {
		sampler.indices[index] = int64(index)
	}
	batcher, err := NewBatcher(32, KeepLast, DefaultCollate)
	if err != nil {
		b.Fatalf("NewBatcher: %v", err)
	}
	loader, err := NewDataLoader(batcher, dataset, sampler, 2, 4)
	if err != nil {
		b.Fatalf("NewDataLoader: %v", err)
	}
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapBytes(b)
	b.ResetTimer()
	var totalWait time.Duration
	var batches int64
	for i := 0; i < b.N; i++ {
		it, err := loader.Iterate(context.Background())
		if err != nil {
			b.Fatalf("Iterate: %v", err)
		}
		for {
			waitStart := time.Now()
			batch, err := it.Next(context.Background())
			totalWait += time.Since(waitStart)
			if errors.Is(err, io.EOF) {
				break
			}
			if err != nil {
				_ = it.Close()
				b.Fatalf("Next: %v", err)
			}
			batches++
			_ = batch
			samplePeak()
		}
		if err := it.Close(); err != nil {
			b.Fatalf("Close: %v", err)
		}
	}
	if batches > 0 {
		b.ReportMetric(float64(totalWait.Nanoseconds())/float64(batches), "wait-ns/batch")
	} else {
		b.Fatalf("no batches observed")
	}
	reportPeak()
}
