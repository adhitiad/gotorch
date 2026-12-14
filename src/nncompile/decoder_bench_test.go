package nncompile

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// Benchmark T33.5: perbandingan eager ForwardWithKV vs
// CompiledDecoderSession pada model dan token identik. Compile
// diukur terpisah dari eksekusi; langkah decode per token selalu
// merupakan spesialisasi bentuk statis baru (panjang KV tumbuh),
// sehingga benchmark decode compiled dengan jujur mencakup biaya
// kompilasi per langkah — bukan steady-state yang disembunyikan.
// Metrik tambahan: plan-peak-bytes dari MemoryPlan graph terkompilasi
// dan counter profil sesi compiler (runs/failed-runs) yang dilaporkan
// sebagai total selama seluruh loop benchmark.

type benchDecoderDims struct {
	vocab, hidden, layers, queryHeads, kvHeads, headDim, intermediate, maxSeq int64
	// elementType kosong berarti Float64 (perilaku lama benchmark T33.5).
	elementType dtype.DType
}

func benchDecoderModel(b *testing.B, dims benchDecoderDims) (*transformer.DecoderOnlyModel, map[string]*nn.Parameter) {
	b.Helper()
	desc, ok := transformer.LookupArchitecture("decoder-only", 0)
	if !ok {
		b.Fatal("decoder-only descriptor missing")
	}
	tie := false
	elementType := dims.elementType
	if elementType == dtype.Invalid {
		elementType = dtype.Float64
	}
	model, err := transformer.NewDecoderOnlyModel("bench-decoder", desc, transformer.ModelConfig{
		VocabularySize:  dims.vocab,
		HiddenDim:       dims.hidden,
		Layers:          dims.layers,
		QueryHeads:      dims.queryHeads,
		KeyValueHeads:   dims.kvHeads,
		IntermediateDim: dims.intermediate,
		HeadDim:         dims.headDim,
		MaxSeqLen:       dims.maxSeq,
		RoPETheta:       10000,
		TieWeights:      &tie,
		DType:           elementType,
		RNG:             nn.NewRNG(1),
	})
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = model.Close() })
	byActual := make(map[string]*nn.Parameter)
	for _, named := range model.Parameters() {
		byActual[named.Name] = named.Parameter
	}
	params := make(map[string]*nn.Parameter)
	for logical, actual := range model.ParameterNameMap() {
		param, ok := byActual[actual]
		if !ok {
			b.Fatalf("logical parameter %q actual %q not found", logical, actual)
		}
		params[logical] = param
	}
	return model, params
}

func benchTinyDecoderDims() benchDecoderDims {
	return benchDecoderDims{vocab: 11, hidden: 8, layers: 2, queryHeads: 2, kvHeads: 1, headDim: 4, intermediate: 16, maxSeq: 4096}
}

func benchTokenTensor(b *testing.B, tokens []int64, batch, seq int64) *tensor.Tensor {
	b.Helper()
	out, err := tensor.From(tokens, batch, seq)
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = out.Close() })
	return out
}

func benchDecoderSession(b *testing.B, model *transformer.DecoderOnlyModel, params map[string]*nn.Parameter, optimize bool) *CompiledDecoderSession {
	b.Helper()
	session, err := NewCompiledDecoderSessionWithOptions(model, params, provenDecoderKey("rev-bench", "tenant-bench"), DecoderSessionOptions{Optimize: optimize})
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = session.Close() })
	return session
}

func benchReportProfile(b *testing.B, session *CompiledDecoderSession) {
	b.Helper()
	profile := session.compilerS.Profile()
	b.ReportMetric(float64(profile.Runs), "session-runs")
	b.ReportMetric(float64(profile.FailedRuns), "failed-runs")
	b.ReportMetric(float64(profile.PlansCompiled), "plans-compiled")
	if profile.LastRun.PeakBytes > 0 {
		b.ReportMetric(float64(profile.LastRun.PeakBytes), "plan-peak-bytes")
	}
}

// BenchmarkCompileDecoderStep memisahkan biaya kompilasi satu
// spesialisasi langkah decode (lowering + Build + LowerGraph +
// MemoryPlan) dari eksekusi: setiap iterasi memakai panjang KV
// berbeda sehingga cache sesi selalu miss.
func BenchmarkCompileDecoderStep(b *testing.B) {
	model, params := benchDecoderModel(b, benchTinyDecoderDims())
	session := benchDecoderSession(b, model, params, false)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeap(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		contract := DecoderLoweringContract{
			Architecture:   session.arch,
			Specialization: DecoderSpecialization{Batch: 1, SeqLen: 1, KVLength: int64(2 + i), DType: dtype.Float64},
		}
		if _, err := session.stepGraph(context.Background(), contract); err != nil {
			b.Fatal(err)
		}
		samplePeak()
	}
	reportPeak()
	benchReportProfile(b, session)
}

// BenchmarkCompileDecoderStepOptimized sama, tetapi dengan pipeline
// optimasi default aktif — mengukur biaya opt-in per spesialisasi.
func BenchmarkCompileDecoderStepOptimized(b *testing.B) {
	model, params := benchDecoderModel(b, benchTinyDecoderDims())
	session := benchDecoderSession(b, model, params, true)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeap(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		contract := DecoderLoweringContract{
			Architecture:   session.arch,
			Specialization: DecoderSpecialization{Batch: 1, SeqLen: 1, KVLength: int64(2 + i), DType: dtype.Float64},
		}
		if _, err := session.stepGraph(context.Background(), contract); err != nil {
			b.Fatal(err)
		}
		samplePeak()
	}
	reportPeak()
	benchReportProfile(b, session)
}

// BenchmarkCompiledDecoderSessionDecodeStep mengukur satu token
// decode compiled end-to-end termasuk kompilasi spesialisasi baru
// per langkah (prefill di luar timer).
func BenchmarkCompiledDecoderSessionDecodeStep(b *testing.B) {
	model, params := benchDecoderModel(b, benchTinyDecoderDims())
	session := benchDecoderSession(b, model, params, false)
	prefill := benchTokenTensor(b, []int64{1, 2, 3, 4}, 1, 4)
	if _, err := session.Step(context.Background(), prefill); err != nil {
		b.Fatal(err)
	}
	token := benchTokenTensor(b, []int64{7}, 1, 1)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeap(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if session.Len() > 4000 {
			if err := session.Reset(); err != nil {
				b.Fatal(err)
			}
			if _, err := session.Step(context.Background(), prefill); err != nil {
				b.Fatal(err)
			}
		}
		out, err := session.Step(context.Background(), token)
		if err != nil {
			b.Fatal(err)
		}
		_ = out.Close()
		samplePeak()
	}
	reportPeak()
	benchReportProfile(b, session)
}

// BenchmarkEagerDecoderKVDecodeStep adalah lawan eager untuk
// BenchmarkCompiledDecoderSessionDecodeStep: satu langkah
// ForwardWithKV per iterasi dengan tape baru per langkah (pola
// inference runKVStep di transformer).
func BenchmarkEagerDecoderKVDecodeStep(b *testing.B) {
	model, _ := benchDecoderModel(b, benchTinyDecoderDims())
	state, err := transformer.NewKVState(len(model.Blocks))
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = state.Close() })
	token := benchTokenTensor(b, []int64{7}, 1, 1)
	prefill := benchTokenTensor(b, []int64{1, 2, 3, 4}, 1, 4)
	_ = eagerKVStepBench(b, model, state, prefill)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeap(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if state.Len() > 4000 {
			_ = state.Close()
			state, err = transformer.NewKVState(len(model.Blocks))
			if err != nil {
				b.Fatal(err)
			}
			b.Cleanup(func() { _ = state.Close() })
			_ = eagerKVStepBench(b, model, state, prefill)
		}
		_ = eagerKVStepBench(b, model, state, token)
		samplePeak()
	}
	reportPeak()
}

func eagerKVStepBench(b *testing.B, model *transformer.DecoderOnlyModel, state *transformer.KVState, tokens *tensor.Tensor) []float64 {
	b.Helper()
	tape, err := nn.NewTape()
	if err != nil {
		b.Fatal(err)
	}
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		b.Fatal(err)
	}
	vars, err := tape.NewVariable(tokens, false)
	if err != nil {
		b.Fatal(err)
	}
	out, err := model.ForwardWithKV(ctx, vars, state)
	if err != nil {
		b.Fatal(err)
	}
	val, err := out.Value()
	if err != nil {
		b.Fatal(err)
	}
	defer val.Close()
	values, err := tensor.Read[float64](val)
	if err != nil {
		b.Fatal(err)
	}
	return values
}

// BenchmarkCompiledDecoderSessionPrefillSteadyState mengukur prefill
// bentuk tetap yang berulang: graph ter-cache sesi dipakai ulang,
// Reset antar-iterasi hanya membuang state KV.
func BenchmarkCompiledDecoderSessionPrefillSteadyState(b *testing.B) {
	model, params := benchDecoderModel(b, benchTinyDecoderDims())
	session := benchDecoderSession(b, model, params, false)
	prefill := make([]int64, 8)
	for i := range prefill {
		prefill[i] = int64((i*3 + 1) % 11)
	}
	prefillTensor := benchTokenTensor(b, prefill, 1, 8)
	if _, err := session.Step(context.Background(), prefillTensor); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeap(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := session.Reset(); err != nil {
			b.Fatal(err)
		}
		out, err := session.Step(context.Background(), prefillTensor)
		if err != nil {
			b.Fatal(err)
		}
		_ = out.Close()
		samplePeak()
	}
	reportPeak()
	benchReportProfile(b, session)
}

// BenchmarkEagerDecoderFullForward adalah baseline eager full-forward
// untuk urutan yang sama dengan prefill steady-state compiled.
func BenchmarkEagerDecoderFullForward(b *testing.B) {
	model, _ := benchDecoderModel(b, benchTinyDecoderDims())
	tokens := make([]int64, 8)
	for i := range tokens {
		tokens[i] = int64((i*3 + 1) % 11)
	}
	tokenTensor := benchTokenTensor(b, tokens, 1, 8)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeap(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		tape, nctx := benchTape(b)
		vars, err := tape.NewVariable(tokenTensor, false)
		if err != nil {
			b.Fatal(err)
		}
		out, err := model.Forward(nctx, vars, nil)
		if err != nil {
			b.Fatal(err)
		}
		val, err := out.Value()
		if err != nil {
			b.Fatal(err)
		}
		_ = val.Close()
		_ = tape.Close()
		samplePeak()
	}
	reportPeak()
}

// Workload berukuran lebih besar untuk melihat apakah overhead
// dispatch compiled teramortisasi pada bentuk yang lebih gemuk.
func benchSizedDecoderDims() benchDecoderDims {
	return benchDecoderDims{vocab: 256, hidden: 128, layers: 2, queryHeads: 4, kvHeads: 2, headDim: 32, intermediate: 512, maxSeq: 4096}
}

func BenchmarkCompiledDecoderSessionPrefillSteadyStateSized(b *testing.B) {
	model, params := benchDecoderModel(b, benchSizedDecoderDims())
	session := benchDecoderSession(b, model, params, false)
	tokens := make([]int64, 32)
	for i := range tokens {
		tokens[i] = int64((i*7 + 3) % 256)
	}
	prefillTensor32 := benchTokenTensor(b, tokens, 2, 16)
	if _, err := session.Step(context.Background(), prefillTensor32); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeap(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := session.Reset(); err != nil {
			b.Fatal(err)
		}
		out, err := session.Step(context.Background(), prefillTensor32)
		if err != nil {
			b.Fatal(err)
		}
		_ = out.Close()
		samplePeak()
	}
	reportPeak()
	benchReportProfile(b, session)
}

// eagerKVStepBenchBorrowed adalah lawan eager jalur produksi pasca-T48.4:
// context borrowed-leaves (jalur cepat Linear/TokenEmbedding) dan
// registry context dilepas per langkah.
func eagerKVStepBenchBorrowed(b *testing.B, model *transformer.DecoderOnlyModel, state *transformer.KVState, tokens *tensor.Tensor) {
	b.Helper()
	tape, err := nn.NewTape()
	if err != nil {
		b.Fatal(err)
	}
	defer tape.Close()
	ctx, err := nn.NewContextWithBorrowedLeaves(tape)
	if err != nil {
		b.Fatal(err)
	}
	defer ctx.ReleaseComputeRegistry()
	vars, err := tape.NewVariable(tokens, false)
	if err != nil {
		b.Fatal(err)
	}
	out, err := model.ForwardWithKV(ctx, vars, state)
	if err != nil {
		b.Fatal(err)
	}
	val, err := out.Value()
	if err != nil {
		b.Fatal(err)
	}
	defer val.Close()
}

func benchCompiledDecodeLoop(b *testing.B, session *CompiledDecoderSession, prefill, token *tensor.Tensor) {
	b.Helper()
	if _, err := session.Step(context.Background(), prefill); err != nil {
		b.Fatal(err)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if session.Len() > 512 {
			if err := session.Reset(); err != nil {
				b.Fatal(err)
			}
			if _, err := session.Step(context.Background(), prefill); err != nil {
				b.Fatal(err)
			}
		}
		out, err := session.Step(context.Background(), token)
		if err != nil {
			b.Fatal(err)
		}
		_ = out.Close()
	}
}

func benchEagerDecodeLoop(b *testing.B, model *transformer.DecoderOnlyModel, prefill, token *tensor.Tensor, borrowed bool) {
	b.Helper()
	state, err := transformer.NewKVState(len(model.Blocks))
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = state.Close() })
	step := eagerKVStepBench
	if borrowed {
		step = func(b *testing.B, m *transformer.DecoderOnlyModel, s *transformer.KVState, t *tensor.Tensor) []float64 {
			eagerKVStepBenchBorrowed(b, m, s, t)
			return nil
		}
	}
	_ = step(b, model, state, prefill)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if state.Len() > 512 {
			_ = state.Close()
			state, err = transformer.NewKVState(len(model.Blocks))
			if err != nil {
				b.Fatal(err)
			}
			b.Cleanup(func() { _ = state.Close() })
			_ = step(b, model, state, prefill)
		}
		_ = step(b, model, state, token)
	}
}

// BenchmarkCompiledDecoderSessionDecodeStepSized dan
// BenchmarkEagerDecoderKVDecodeStepSized adalah pasangan decode pada
// skala menengah (hidden 128) — lawan dari pasangan tiny T33.5 untuk
// melihat apakah overhead compiled teramortisasi pada bentuk gemuk.
func BenchmarkCompiledDecoderSessionDecodeStepSized(b *testing.B) {
	model, params := benchDecoderModel(b, benchSizedDecoderDims())
	session := benchDecoderSession(b, model, params, false)
	prefill := benchTokenTensor(b, []int64{1, 2, 3, 4}, 1, 4)
	token := benchTokenTensor(b, []int64{7}, 1, 1)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeap(b)
	b.ResetTimer()
	// Loop mengikuti pola benchCompiledDecodeLoop tetapi sampel heap
	// per langkah dipertahankan seperti benchmark tiny.
	if _, err := session.Step(context.Background(), prefill); err != nil {
		b.Fatal(err)
	}
	for i := 0; i < b.N; i++ {
		if session.Len() > 512 {
			if err := session.Reset(); err != nil {
				b.Fatal(err)
			}
			if _, err := session.Step(context.Background(), prefill); err != nil {
				b.Fatal(err)
			}
		}
		out, err := session.Step(context.Background(), token)
		if err != nil {
			b.Fatal(err)
		}
		_ = out.Close()
		samplePeak()
	}
	reportPeak()
	benchReportProfile(b, session)
}

func BenchmarkEagerDecoderKVDecodeStepSized(b *testing.B) {
	model, _ := benchDecoderModel(b, benchSizedDecoderDims())
	prefill := benchTokenTensor(b, []int64{1, 2, 3, 4}, 1, 4)
	token := benchTokenTensor(b, []int64{7}, 1, 1)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeap(b)
	benchEagerDecodeLoop(b, model, prefill, token, false)
	samplePeak()
	reportPeak()
}

// benchSmolShapedDecoderDims adalah bentuk SmolLM2 yang diperkecil
// kedalamannya (hidden/head/intermediate penuh, 4 layer, vocab 4096)
// dalam float32 — skala relevan untuk evaluasi lane compiled T48.4
// terhadap eager jalur cepat produksi (borrowed).
func benchSmolShapedDecoderDims() benchDecoderDims {
	return benchDecoderDims{vocab: 4096, hidden: 576, layers: 4, queryHeads: 9, kvHeads: 3, headDim: 64, intermediate: 1536, maxSeq: 4096, elementType: dtype.Float32}
}

func BenchmarkCompiledDecoderSessionDecodeStepSmolShaped(b *testing.B) {
	model, params := benchDecoderModel(b, benchSmolShapedDecoderDims())
	session := benchDecoderSession(b, model, params, false)
	prefill := benchTokenTensor(b, []int64{1, 2, 3, 4, 5}, 1, 5)
	token := benchTokenTensor(b, []int64{7}, 1, 1)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeap(b)
	b.ResetTimer()
	benchCompiledDecodeLoop(b, session, prefill, token)
	samplePeak()
	reportPeak()
	benchReportProfile(b, session)
}

func BenchmarkEagerDecoderKVDecodeStepSmolShaped(b *testing.B) {
	model, _ := benchDecoderModel(b, benchSmolShapedDecoderDims())
	prefill := benchTokenTensor(b, []int64{1, 2, 3, 4, 5}, 1, 5)
	token := benchTokenTensor(b, []int64{7}, 1, 1)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeap(b)
	benchEagerDecodeLoop(b, model, prefill, token, true)
	samplePeak()
	reportPeak()
}

func BenchmarkEagerDecoderFullForwardSized(b *testing.B) {
	model, _ := benchDecoderModel(b, benchSizedDecoderDims())
	tokens := make([]int64, 32)
	for i := range tokens {
		tokens[i] = int64((i*7 + 3) % 256)
	}
	tokenTensor := benchTokenTensor(b, tokens, 2, 16)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeap(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		tape, nctx := benchTape(b)
		vars, err := tape.NewVariable(tokenTensor, false)
		if err != nil {
			b.Fatal(err)
		}
		out, err := model.Forward(nctx, vars, nil)
		if err != nil {
			b.Fatal(err)
		}
		val, err := out.Value()
		if err != nil {
			b.Fatal(err)
		}
		_ = val.Close()
		_ = tape.Close()
		samplePeak()
	}
	reportPeak()
}
