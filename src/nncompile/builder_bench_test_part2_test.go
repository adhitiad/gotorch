package nncompile

import (
	"context"
	"fmt"
	"testing"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
)

func BenchmarkEagerEncoderBlock(b *testing.B) {
	block := benchEncoderBlock(b)
	tape, nctx := benchTape(b)
	xv := benchVar(b, tape, patternValues(2*16*64), 2, 16, 64)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeap(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, err := block.Forward(nctx, xv, nil)
		if err != nil {
			b.Fatal(err)
		}
		val, err := out.Value()
		if err != nil {
			b.Fatal(err)
		}
		_ = val.Close()
		samplePeak()
	}
	reportPeak()
}

// BenchmarkCompiledEncoderBlockParallelVsSerial mengukur ongkos eksekusi
// paralel (sinkronisasi atomik/lock) versus serial pada plan kecil yang sama.
func BenchmarkCompiledEncoderBlockParallelVsSerial(b *testing.B) {
	for _, parallel := range []bool{true, false} {
		b.Run(fmt.Sprintf("parallel=%v", parallel), func(b *testing.B) {
			block := benchEncoderBlock(b)
			graph, x := benchEncoderGraph(b, block)
			cfg := compiler.DefaultSessionConfig()
			cfg.Parallel = parallel
			cfg.MaxWorkers = 4
			sess := compiler.NewSession(cfg)
			if err := sess.Start(context.Background()); err != nil {
				b.Fatal(err)
			}
			b.Cleanup(func() { _ = sess.Close() })
			compiled, err := sess.Compile(context.Background(), graph)
			if err != nil {
				b.Fatal(err)
			}
			xt := benchFloatTensor(b, patternValues(2*16*64), 2, 16, 64)
			inputs := map[compiler.ValueID]any{x.ID: xt}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				outs, _, err := sess.Run(context.Background(), compiled, inputs)
				if err != nil {
					b.Fatal(err)
				}
				benchCloseOutputs(outs)
			}
		})
	}
}

func BenchmarkCompiledEncoderBlockSteadyState(b *testing.B) {
	block := benchEncoderBlock(b)
	graph, x := benchEncoderGraph(b, block)
	sess, compiled := benchSessionCompiled(b, graph)
	xt := benchFloatTensor(b, patternValues(2*16*64), 2, 16, 64)
	inputs := map[compiler.ValueID]any{x.ID: xt}
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeap(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		outs, _, err := sess.Run(context.Background(), compiled, inputs)
		if err != nil {
			b.Fatal(err)
		}
		benchCloseOutputs(outs)
		samplePeak()
	}
	reportPeak()
}

// BenchmarkCompiledEncoderBlockSteadyStateNoSlotReuse sama seperti
// BenchmarkCompiledEncoderBlockSteadyState tetapi MemoryPlan dilepas dari
// artefak terkompilasi sehingga Session.Run tidak mengaktifkan reuse slot
// (perilaku lama: alokasi segar per step). Pasangan A/B ini mengukur efek
// murni reuse slot MemoryPlan pada workload yang sama.
func BenchmarkCompiledEncoderBlockSteadyStateNoSlotReuse(b *testing.B) {
	block := benchEncoderBlock(b)
	graph, x := benchEncoderGraph(b, block)
	sess, compiled := benchSessionCompiled(b, graph)
	compiled.Memory = nil
	xt := benchFloatTensor(b, patternValues(2*16*64), 2, 16, 64)
	inputs := map[compiler.ValueID]any{x.ID: xt}
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeap(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		outs, _, err := sess.Run(context.Background(), compiled, inputs)
		if err != nil {
			b.Fatal(err)
		}
		benchCloseOutputs(outs)
		samplePeak()
	}
	reportPeak()
}

// BenchmarkCompiledEncoderBlockOptimizedSteadyState sama seperti
// steady-state biasa, tetapi graph melewati pipeline optimasi default
// (termasuk fusion) sebelum Session.Compile.
func BenchmarkCompiledEncoderBlockOptimizedSteadyState(b *testing.B) {
	block := benchEncoderBlock(b)
	graph, x := benchEncoderGraph(b, block)
	if _, err := compiler.RunPipeline(graph, &compiler.PassConfig{}); err != nil {
		b.Fatal(err)
	}
	sess, compiled := benchSessionCompiled(b, graph)
	xt := benchFloatTensor(b, patternValues(2*16*64), 2, 16, 64)
	inputs := map[compiler.ValueID]any{x.ID: xt}
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeap(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		outs, _, err := sess.Run(context.Background(), compiled, inputs)
		if err != nil {
			b.Fatal(err)
		}
		benchCloseOutputs(outs)
		samplePeak()
	}
	reportPeak()
}

func BenchmarkCompiledEncoderBlockRunCPU(b *testing.B) {
	block := benchEncoderBlock(b)
	graph, x := benchEncoderGraph(b, block)
	xt := benchFloatTensor(b, patternValues(2*16*64), 2, 16, 64)
	inputs := map[compiler.ValueID]any{x.ID: xt}
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeap(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		outs, err := compiler.RunCPU(context.Background(), graph, inputs)
		if err != nil {
			b.Fatal(err)
		}
		benchCloseOutputs(outs)
		samplePeak()
	}
	reportPeak()
}

func benchLargeLinearGraph(b *testing.B, layer *nn.Linear, sigmoid *nn.Activation) (*compiler.Graph, *compiler.Value) {
	b.Helper()
	bb := NewBuilder("bench-linear-large")
	x := bb.Input(dtype.Float64, []int64{256, 1024})
	y := bb.Activation(sigmoid, bb.Linear(layer, x))
	if y == nil {
		b.Fatal("large linear+sigmoid lowering failed")
	}
	bb.Output(y)
	graph, err := bb.Build()
	if err != nil {
		b.Fatal(err)
	}
	return graph, x
}

// BenchmarkEagerLinearLarge dan BenchmarkCompiledLinearLargeSteadyState
// mengukur workload yang sama pada ukuran yang matmulnya mendominasi
// overhead dispatch ([256,1024] x [1024,1024] float64).
func BenchmarkEagerLinearLarge(b *testing.B) {
	layer := benchLinear(b, 1024, 1024)
	sigmoid := benchSigmoid(b)
	tape, nctx := benchTape(b)
	xv := benchVar(b, tape, patternValues(256*1024), 256, 1024)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeap(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		projected, err := layer.Forward(nctx, xv)
		if err != nil {
			b.Fatal(err)
		}
		out, err := sigmoid.Forward(nctx, projected)
		if err != nil {
			b.Fatal(err)
		}
		val, err := out.Value()
		if err != nil {
			b.Fatal(err)
		}
		_ = val.Close()
		samplePeak()
	}
	reportPeak()
}

func BenchmarkCompiledLinearLargeSteadyState(b *testing.B) {
	layer := benchLinear(b, 1024, 1024)
	sigmoid := benchSigmoid(b)
	graph, x := benchLargeLinearGraph(b, layer, sigmoid)
	sess, compiled := benchSessionCompiled(b, graph)
	xt := benchFloatTensor(b, patternValues(256*1024), 256, 1024)
	inputs := map[compiler.ValueID]any{x.ID: xt}
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeap(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		outs, _, err := sess.Run(context.Background(), compiled, inputs)
		if err != nil {
			b.Fatal(err)
		}
		benchCloseOutputs(outs)
		samplePeak()
	}
	reportPeak()
}

// BenchmarkCompileEncoderBlock memisahkan waktu lowering+Build+plan
// untuk graph blok encoder dari waktu eksekusinya.
func BenchmarkCompileEncoderBlock(b *testing.B) {
	block := benchEncoderBlock(b)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeap(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		graph, _ := benchEncoderGraph(b, block)
		if _, err := compiler.LowerGraph(graph, compiler.NewKernelSelector(nil), 1); err != nil {
			b.Fatal(err)
		}
		samplePeak()
	}
	reportPeak()
}
