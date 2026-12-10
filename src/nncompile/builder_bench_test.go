package nncompile

import (
	"context"
	"runtime"
	"testing"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// Benchmark T29.5: perbandingan eager (tape nn) vs compiled untuk graph
// hasil lowering pada input/shape/dtype yang identik. Steady-state
// compiled memakai Session (Compile sekali); RunCPU mengukur
// lower+run per panggilan; benchmark Compile* memisahkan waktu
// lowering+Build+LowerGraph dari eksekusi. Semua benchmark melaporkan
// alokasi Go (ReportAllocs, dibaca dengan -benchmem) dan sampling
// peak-heap proses; metrik tambahan plan-peak-bytes adalah puncak
// MemoryPlan statis graph compiled (bukan pengukuran alokasi aktual).

// benchPeakHeap menyampling HeapInuse proses selama benchmark dan
// melaporkannya sebagai peak-heap-bytes. Nilainya adalah heap global
// proses (bukan per-operasi), mengandung noise antar-run, sehingga
// hanya dapat dibandingkan dalam konteks run/lingkungan yang sama.
func benchPeakHeap(b *testing.B) (sample func(), report func()) {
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

func benchTape(b *testing.B) (*autograd.Tape, *nn.Context) {
	b.Helper()
	tape, err := nn.NewTape()
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = tape.Close() })
	nctx, err := nn.NewContext(tape)
	if err != nil {
		b.Fatal(err)
	}
	return tape, nctx
}

func benchVar(b *testing.B, tape *autograd.Tape, values []float64, shape ...int64) *autograd.Variable {
	b.Helper()
	xt, err := tensor.From(values, shape...)
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = xt.Close() })
	v, err := tape.NewVariable(xt, false)
	if err != nil {
		b.Fatal(err)
	}
	return v
}

func benchFloatTensor(b *testing.B, values []float64, shape ...int64) *tensor.Tensor {
	b.Helper()
	xt, err := tensor.From(values, shape...)
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = xt.Close() })
	return xt
}

func benchSessionCompiled(b *testing.B, graph *compiler.Graph) (*compiler.Session, *compiler.CompiledGraph) {
	b.Helper()
	sess := compiler.NewSession(compiler.DefaultSessionConfig())
	if err := sess.Start(context.Background()); err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = sess.Close() })
	compiled, err := sess.Compile(context.Background(), graph)
	if err != nil {
		b.Fatal(err)
	}
	if mp, err := compiler.NewMemoryPlan(graph, compiled.Plan); err == nil {
		b.ReportMetric(float64(mp.PeakBytes()), "plan-peak-bytes")
		b.Logf("memory plan peak=%d total=%d allocators=%d", mp.PeakBytes(), mp.TotalBytes(), mp.MaxAllocators())
	}
	return sess, compiled
}

func benchCloseOutputs(outs map[compiler.ValueID]*tensor.Tensor) {
	for _, tv := range outs {
		_ = tv.Close()
	}
}

func benchLinear(b *testing.B, in, out int64) *nn.Linear {
	b.Helper()
	layer, err := nn.NewLinear("bench-fc", nn.LinearConfig{In: in, Out: out, DType: dtype.Float64, Bias: true, RNG: nn.NewRNG(7)})
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = layer.Close() })
	return layer
}

func benchSigmoid(b *testing.B) *nn.Activation {
	b.Helper()
	act, err := nn.NewSigmoid("bench-sig")
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = act.Close() })
	return act
}

func benchLinearSigmoidGraph(b *testing.B, layer *nn.Linear, sigmoid *nn.Activation) (*compiler.Graph, *compiler.Value) {
	b.Helper()
	bb := NewBuilder("bench-linear-sigmoid")
	x := bb.Input(dtype.Float64, []int64{64, 128})
	y := bb.Activation(sigmoid, bb.Linear(layer, x))
	if y == nil {
		b.Fatal("linear+sigmoid lowering failed")
	}
	bb.Output(y)
	graph, err := bb.Build()
	if err != nil {
		b.Fatal(err)
	}
	return graph, x
}

// BenchmarkEagerLinearSigmoid adalah baseline eager tape untuk workload
// yang sama persis dengan varian compiled di bawah. Tape tumbuh per
// iterasi (biaya model eager) dan dicatat apa adanya.
func BenchmarkEagerLinearSigmoid(b *testing.B) {
	layer := benchLinear(b, 128, 256)
	sigmoid := benchSigmoid(b)
	tape, nctx := benchTape(b)
	xv := benchVar(b, tape, patternValues(64*128), 64, 128)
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

// BenchmarkCompiledLinearSigmoidSteadyState mengukur eksekusi compiled
// steady-state lewat Session (Compile sekali di luar timer). Per-run
// Session tetap mematerialisasi konstanta graph dari tabelnya.
func BenchmarkCompiledLinearSigmoidSteadyState(b *testing.B) {
	layer := benchLinear(b, 128, 256)
	sigmoid := benchSigmoid(b)
	graph, x := benchLinearSigmoidGraph(b, layer, sigmoid)
	sess, compiled := benchSessionCompiled(b, graph)
	xt := benchFloatTensor(b, patternValues(64*128), 64, 128)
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

// BenchmarkCompiledLinearSigmoidRunCPU mengukur compiler.RunCPU per
// panggilan, yang menurunkan (LowerGraph) ulang pada setiap panggilan.
func BenchmarkCompiledLinearSigmoidRunCPU(b *testing.B) {
	layer := benchLinear(b, 128, 256)
	sigmoid := benchSigmoid(b)
	graph, x := benchLinearSigmoidGraph(b, layer, sigmoid)
	xt := benchFloatTensor(b, patternValues(64*128), 64, 128)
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

// BenchmarkCompileLinearSigmoid memisahkan waktu lowering+Build+plan
// dari eksekusi: graph dibangun dari nol pada setiap iterasi.
func BenchmarkCompileLinearSigmoid(b *testing.B) {
	layer := benchLinear(b, 128, 256)
	sigmoid := benchSigmoid(b)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeap(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		graph, _ := benchLinearSigmoidGraph(b, layer, sigmoid)
		if _, err := compiler.LowerGraph(graph, compiler.NewKernelSelector(nil), 1); err != nil {
			b.Fatal(err)
		}
		samplePeak()
	}
	reportPeak()
}

func benchConvReluModules(b *testing.B) (*nn.Conv2D, *nn.Activation) {
	b.Helper()
	conv, err := nn.NewConv2D("bench-conv", nn.Conv2DConfig{
		InChannels: 16, OutChannels: 32, KernelH: 3, KernelW: 3,
		Stride: 1, Padding: 1, DType: dtype.Float64, Bias: true, RNG: nn.NewRNG(11),
	})
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = conv.Close() })
	relu, err := nn.NewReLU("bench-relu")
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = relu.Close() })
	return conv, relu
}

func benchConvReluGraph(b *testing.B, conv *nn.Conv2D, relu *nn.Activation) (*compiler.Graph, *compiler.Value) {
	b.Helper()
	bb := NewBuilder("bench-conv-relu")
	x := bb.Input(dtype.Float64, []int64{2, 16, 28, 28})
	y := bb.Activation(relu, bb.Conv2D(conv, x))
	if y == nil {
		b.Fatal("conv+relu lowering failed")
	}
	bb.Output(y)
	graph, err := bb.Build()
	if err != nil {
		b.Fatal(err)
	}
	return graph, x
}

func BenchmarkEagerConvRelu(b *testing.B) {
	conv, relu := benchConvReluModules(b)
	tape, nctx := benchTape(b)
	xv := benchVar(b, tape, patternValues(2*16*28*28), 2, 16, 28, 28)
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeap(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		projected, err := conv.Forward(nctx, xv)
		if err != nil {
			b.Fatal(err)
		}
		out, err := relu.Forward(nctx, projected)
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

func BenchmarkCompiledConvReluSteadyState(b *testing.B) {
	conv, relu := benchConvReluModules(b)
	graph, x := benchConvReluGraph(b, conv, relu)
	sess, compiled := benchSessionCompiled(b, graph)
	xt := benchFloatTensor(b, patternValues(2*16*28*28), 2, 16, 28, 28)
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

func BenchmarkCompiledConvReluRunCPU(b *testing.B) {
	conv, relu := benchConvReluModules(b)
	graph, x := benchConvReluGraph(b, conv, relu)
	xt := benchFloatTensor(b, patternValues(2*16*28*28), 2, 16, 28, 28)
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

func benchEncoderBlock(b *testing.B) *transformer.EncoderBlock {
	b.Helper()
	block, err := transformer.NewEncoderBlock("bench-enc", transformer.BlockConfig{
		Attention: transformer.AttentionConfig{
			ModelDim: 64, QueryHeads: 4, HeadDim: 16,
			DType: dtype.Float64, RNG: nn.NewRNG(53),
		},
		HiddenDim:   128,
		Norm:        transformer.NormLayer,
		FeedForward: transformer.FeedForwardGELUTanh,
	})
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = block.Close() })
	return block
}

func benchEncoderGraph(b *testing.B, block *transformer.EncoderBlock) (*compiler.Graph, *compiler.Value) {
	b.Helper()
	bb := NewBuilder("bench-encoder")
	x := bb.Input(dtype.Float64, []int64{2, 16, 64})
	y := bb.EncoderBlock(block, x, nil)
	if y == nil {
		b.Fatal("encoder lowering failed")
	}
	bb.Output(y)
	graph, err := bb.Build()
	if err != nil {
		b.Fatal(err)
	}
	return graph, x
}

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
