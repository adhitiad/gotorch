package inference

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/interop"
)

// buildBenchGGUF membangun GGUF llama sintetis yang lebih besar dari
// fixture minimal untuk benchmark T30.3 (konteks 128, hidden 32, 2 layer).
func buildBenchGGUF(t testing.TB) []byte {
	t.Helper()
	builder := newGGUFBuilder()
	const (
		vocab      = 64
		hidden     = 32
		layers     = 2
		queryHeads = 4
		kvHeads    = 2
		headDim    = 8
		inter      = 128
		ctxLen     = 128
	)
	addMetaU32 := func(key string, v uint32) {
		builder.addMetadata(key, interop.GGUFValueUint32, func() { builder.writeU32(v) })
	}
	builder.addMetadata("general.architecture", interop.GGUFValueString, func() { builder.writeString("llama") })
	addMetaU32("llama.vocab_size", vocab)
	addMetaU32("llama.embedding_length", hidden)
	addMetaU32("llama.block_count", layers)
	addMetaU32("llama.attention.head_count", queryHeads)
	addMetaU32("llama.attention.head_count_kv", kvHeads)
	addMetaU32("llama.context_length", ctxLen)
	addMetaU32("general.alignment", 32)
	builder.addMetadata("llama.rope.theta", interop.GGUFValueFloat32, func() { builder.writeF32(10000) })
	builder.addMetadata("tokenizer.ggml.model", interop.GGUFValueString, func() { builder.writeString("llama") })

	fill := func(elems int, pattern byte) []byte {
		// Nilai float32 yang wajar di [0,5, 2,0]. Pola byte mentah (mis.
		// 0x21212121) adalah bilangan sangat kecil (~1e-19) yang underflow ke
		// nol sepanjang forward sintetis dan membuat logits menjadi NaN.
		bits := math.Float32bits(float32(pattern%4)*0.5 + 0.5)
		data := make([]byte, elems*4)
		for i := 0; i < elems; i++ {
			binary.LittleEndian.PutUint32(data[i*4:], bits)
		}
		return data
	}
	builder.addTensor("token_embd.weight", []uint64{vocab, hidden}, interop.GGMLTypeF32, fill(vocab*hidden, 0x21))
	builder.addTensor("output_norm.weight", []uint64{hidden}, interop.GGMLTypeF32, fill(hidden, 0x11))
	builder.addTensor("output.weight", []uint64{vocab, hidden}, interop.GGMLTypeF32, fill(vocab*hidden, 0x22))
	for layer := 0; layer < layers; layer++ {
		prefix := fmt.Sprintf("blk.%d.", layer)
		builder.addTensor(prefix+"attn_norm.weight", []uint64{hidden}, interop.GGMLTypeF32, fill(hidden, 0x31))
		builder.addTensor(prefix+"attn_q.weight", []uint64{queryHeads * headDim, hidden}, interop.GGMLTypeF32, fill(queryHeads*headDim*hidden, 0x41))
		builder.addTensor(prefix+"attn_k.weight", []uint64{kvHeads * headDim, hidden}, interop.GGMLTypeF32, fill(kvHeads*headDim*hidden, 0x51))
		builder.addTensor(prefix+"attn_v.weight", []uint64{kvHeads * headDim, hidden}, interop.GGMLTypeF32, fill(kvHeads*headDim*hidden, 0x61))
		builder.addTensor(prefix+"attn_output.weight", []uint64{hidden, queryHeads * headDim}, interop.GGMLTypeF32, fill(hidden*queryHeads*headDim, 0x71))
		builder.addTensor(prefix+"ffn_norm.weight", []uint64{hidden}, interop.GGMLTypeF32, fill(hidden, 0x81))
		builder.addTensor(prefix+"ffn_gate.weight", []uint64{inter, hidden}, interop.GGMLTypeF32, fill(inter*hidden, 0x91))
		builder.addTensor(prefix+"ffn_up.weight", []uint64{inter, hidden}, interop.GGMLTypeF32, fill(inter*hidden, 0xa1))
		builder.addTensor(prefix+"ffn_down.weight", []uint64{hidden, inter}, interop.GGMLTypeF32, fill(hidden*inter, 0xb1))
	}
	return builder.build()
}

func loadBenchGGUFModel(t testing.TB) LoadedModel {
	t.Helper()
	data := buildBenchGGUF(t)
	dir := t.TempDir()
	path := filepath.Join(dir, "bench.gguf")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatalf("write bench GGUF: %v", err)
	}
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		t.Fatalf("ParseGGUFFile: %v", err)
	}
	t.Cleanup(func() { _ = file.Close() })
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
		tensorInfos = append(tensorInfos, TensorInfo{Name: info.Name, DType: "F32", Dimensions: dims, ByteSize: info.ByteSize, QuantType: "none"})
	}
	art := &ModelArtifact{Format: ModelFormatGGUF, Path: path, TensorInfos: tensorInfos}
	loader, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32"})
	if err != nil {
		t.Fatalf("NewGGUFModelLoader: %v", err)
	}
	model, err := loader.Load(context.Background())
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	t.Cleanup(func() { _ = model.Close(context.Background()) })
	return model
}

// BenchmarkScheduledBatchGGUF mengukur throughput scheduler+adapter pada
// model GGUF sintetis: batch sekuensial per worker vs ExecuteConcurrent.
// Tidak ada kernel batched; perbedaan hanya konkurensi goroutine antar
// stream independen (dokumentasi fallback sekuensial T30.3).
func BenchmarkScheduledBatchGGUF(b *testing.B) {
	model := loadBenchGGUFModel(b)
	const requests = 16
	const promptLen = 16
	const maxNew = 8
	prompts := make([][]int64, requests)
	for i := range prompts {
		prompts[i] = make([]int64, promptLen)
		for j := range prompts[i] {
			prompts[i][j] = int64((i + j) % 64)
		}
	}
	runMode := func(mode string, concurrent bool) {
		gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
			Limits:   TextLimits{MaxBatchSize: 1, MaxPromptTokens: 64, MaxNewTokens: maxNew, MaxTotalTokens: 128},
			Sampling: defaultSampling(),
		})
		if err != nil {
			b.Fatalf("NewGGUFGenerator: %v", err)
		}
		defer gen.Close()
		sched, err := NewRequestScheduler(SchedulerConfig{Workers: 1, QueueSize: 64}, gen.InferFunc())
		if err != nil {
			b.Fatalf("NewRequestScheduler: %v", err)
		}
		if err := sched.EnableContinuousBatching(ContinuousBatchConfig{
			Enabled: true, MaxBatchSize: requests, ExecuteConcurrent: concurrent,
		}, schedulerKeyFn); err != nil {
			b.Fatalf("EnableContinuousBatching: %v", err)
		}
		if err := sched.Start(context.Background()); err != nil {
			b.Fatalf("Start: %v", err)
		}
		defer sched.Close()

		b.ReportMetric(0, mode)
		start := time.Now()
		totalTokens := 0
		for iter := 0; iter < b.N; iter++ {
			chans := make([]<-chan *Result, requests)
			for i, prompt := range prompts {
				ch, err := sched.SubmitRequest(context.Background(), prompt, RequestMeta{
					ModelKey: "bench",
					Cost:     CostEstimate{PromptTokens: promptLen, MaxNewTokens: maxNew, TotalTokens: promptLen + maxNew},
				})
				if err != nil {
					b.Fatalf("SubmitRequest: %v", err)
				}
				chans[i] = ch
			}
			for _, ch := range chans {
				res := <-ch
				if res.Err != nil {
					b.Fatalf("scheduled result: %v", res.Err)
				}
				totalTokens += len(res.Data.(*TextResult).GeneratedIDs)
			}
		}
		elapsed := time.Since(start)
		b.ReportMetric(float64(totalTokens)/elapsed.Seconds(), "tok/s")
		b.ReportMetric(elapsed.Seconds()/float64(b.N*requests)*1000, "ms/req")
	}
	b.Run("sequential", func(b *testing.B) { runMode("sequential", false) })
	b.Run("concurrent", func(b *testing.B) { runMode("concurrent", true) })
}

// BenchmarkChunkedPrefillGGUF mengukur efek chunking prefill pada stream
// tunggal (prefill sekaligus vs chunk 8). Chunking tidak dimaksudkan
// mempercepat satu stream; angka ini mendokumentasikan overhead-nya.
func BenchmarkChunkedPrefillGGUF(b *testing.B) {
	model := loadBenchGGUFModel(b)
	prompt := make([]int64, 64)
	for i := range prompt {
		prompt[i] = int64(i % 64)
	}
	runChunk := func(chunk int) {
		gen, err := NewGGUFGenerator(model, nil, GGUFGeneratorOptions{
			Limits:           TextLimits{MaxBatchSize: 1, MaxPromptTokens: 96, MaxNewTokens: 8, MaxTotalTokens: 128},
			Sampling:         defaultSampling(),
			PrefillChunkSize: chunk,
		})
		if err != nil {
			b.Fatalf("NewGGUFGenerator: %v", err)
		}
		defer gen.Close()
		start := time.Now()
		total := 0
		for i := 0; i < b.N; i++ {
			res, err := gen.GenerateIDs(context.Background(), prompt)
			if err != nil {
				b.Fatalf("GenerateIDs: %v", err)
			}
			total += len(res.GeneratedIDs)
		}
		elapsed := time.Since(start)
		b.ReportMetric(float64(total)/elapsed.Seconds(), "tok/s")
		b.ReportMetric(elapsed.Seconds()/float64(b.N)*1000, "ms/req")
	}
	b.Run("unchunked", func(b *testing.B) { runChunk(0) })
	b.Run("chunk8", func(b *testing.B) { runChunk(8) })
}
