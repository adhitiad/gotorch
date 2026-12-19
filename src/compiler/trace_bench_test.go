package compiler

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// benchN adalah ukuran elemen model gating benchmark (cukup besar sehingga
// compute mendominasi overhead, cukup kecil untuk deterministik).
const benchN = 1024

// tracerBenchGraph merekam model gating (Sigmoid -> Mul -> Relu -> Sum) dan
// mengembalikan graph plus peta input yang siap dipakai RunEager/RunCPU.
func tracerBenchGraph(b *testing.B) (*Graph, map[ValueID]any, []*tensor.Tensor) {
	b.Helper()
	var xID, yID ValueID
	g, err := Capture("bench-gating", func(tr *Tracer) {
		x := tr.Input(dtype.Float32, []int64{benchN})
		y := tr.Input(dtype.Float32, []int64{benchN})
		xID, yID = x.ID, y.ID
		s := tr.Sigmoid(x)
		m := tr.Mul(s, y)
		r := tr.Relu(m)
		tr.Output(tr.Sum(r))
	})
	if err != nil {
		b.Fatalf("Capture: %v", err)
	}
	xs := make([]float32, benchN)
	ys := make([]float32, benchN)
	for i := range xs {
		xs[i] = float32(i%17)*0.1 - 0.5
		ys[i] = float32(i%13) * 0.1
	}
	tx, err := tensor.From[float32](xs, benchN)
	if err != nil {
		b.Fatalf("tensor.From x: %v", err)
	}
	ty, err := tensor.From[float32](ys, benchN)
	if err != nil {
		b.Fatalf("tensor.From y: %v", err)
	}
	return g, map[ValueID]any{xID: tx, yID: ty}, []*tensor.Tensor{tx, ty}
}

func closeBenchTensors(tensors []*tensor.Tensor) {
	for _, tv := range tensors {
		if tv != nil {
			_ = tv.Close()
		}
	}
}

// BenchmarkTracerCaptureOverhead mengukur biaya satu-kali Capture() (bangun
// graph + inferensi dtype/shape + validasi), yang diamortisasi sepanjang
// eksekusi graph yang sama.
func BenchmarkTracerCaptureOverhead(b *testing.B) {
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, err := Capture("bench-gating", func(tr *Tracer) {
			x := tr.Input(dtype.Float32, []int64{benchN})
			y := tr.Input(dtype.Float32, []int64{benchN})
			s := tr.Sigmoid(x)
			m := tr.Mul(s, y)
			r := tr.Relu(m)
			tr.Output(tr.Sum(r))
		})
		if err != nil {
			b.Fatalf("Capture: %v", err)
		}
	}
}

// BenchmarkTracerGatingRunEager mengukur eksekusi eager graph (node-per-node,
// tanpa planning) dari model gating yang direkam tracer.
func BenchmarkTracerGatingRunEager(b *testing.B) {
	g, inputs, tensors := tracerBenchGraph(b)
	defer closeBenchTensors(tensors)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		outs, err := RunEager(context.Background(), g, inputs)
		if err != nil {
			b.Fatalf("RunEager: %v", err)
		}
		for _, tv := range outs {
			_ = tv.Close()
		}
	}
}

// BenchmarkTracerGatingRunCPU mengukur eksekusi compiled (LowerGraph plan +
// CPU dispatch) dari model gating yang sama. Memuat biaya planning per panggilan
// karena RunCPU tidak meng-cache plan antar panggilan.
func BenchmarkTracerGatingRunCPU(b *testing.B) {
	g, inputs, tensors := tracerBenchGraph(b)
	defer closeBenchTensors(tensors)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		outs, err := RunCPU(context.Background(), g, inputs)
		if err != nil {
			b.Fatalf("RunCPU: %v", err)
		}
		for _, tv := range outs {
			_ = tv.Close()
		}
	}
}

// BenchmarkTracerGatingCompiledSteadyState mengukur eksekusi compiled
// steady-state dari model gating yang SAMA: plan, registry, executor, memory
// plan, dan engine dibangun sekali (mencerminkan setup RunCPUWithSelector —
// workers=1, tanpa pass fusion karena RunCPU pun tidak menjalankan
// RunPipeline/FuseGraph), lalu hanya engine.Run yang di-loop. Perbandingan
// menjadi apples-to-apples dengan BenchmarkTracerGatingRunEager/RunCPU:
// RunCPU membangun ulang plan+registry+executor setiap panggilan, sedangkan
// steady-state mengamortisasi seluruh biaya konstruksi itu.
//
// Tensor hasil tiap run ditutup setiap iterasi (input pemanggil di-keep,
// alias pointer di-dedup) sesuai kontrak kepemilikan engine; ini juga biaya
// nyata pemanggil atas output yang dimiliki pemanggil.
func BenchmarkTracerGatingCompiledSteadyState(b *testing.B) {
	g, inputs, tensors := tracerBenchGraph(b)
	defer closeBenchTensors(tensors)

	plan, err := LowerGraph(g, NewKernelSelector(nil), 1)
	if err != nil {
		b.Fatalf("LowerGraph: %v", err)
	}
	registry, err := compute.NewDefaultCPURegistry()
	if err != nil {
		b.Fatalf("NewDefaultCPURegistry: %v", err)
	}
	defer func() { _ = registry.Close() }()
	exec, err := NewCPUExecutor(plan, registry)
	if err != nil {
		b.Fatalf("NewCPUExecutor: %v", err)
	}
	// Urutan defer LIFO: executor ditutup sebelum registry (pola RunCPU).
	defer func() { _ = exec.Close() }()
	// Slot reuse: kegagalan memory planning berarti eksekusi tanpa reuse
	// (alokasi segar per step), sama seperti RunCPU — bukan error.
	if memPlan, memErr := NewMemoryPlan(g, plan); memErr == nil {
		if _, withErr := exec.WithMemoryPlan(memPlan); withErr != nil {
			b.Fatalf("WithMemoryPlan: %v", withErr)
		}
	}
	if err := exec.LoadConstants(g); err != nil {
		b.Fatalf("LoadConstants: %v", err)
	}
	engine := NewExecutionEngine(plan, exec)
	for id, tv := range inputs {
		engine.SetInputValue(id, tv)
	}

	// keep = tensor input pemanggil (tidak pernah ditutup); closed
	// menduplikasi nilai ber-alias (output graph = hasil step terakhir).
	keep := make(map[*tensor.Tensor]bool, len(inputs))
	for _, v := range inputs {
		if tt, ok := v.(*tensor.Tensor); ok && tt != nil {
			keep[tt] = true
		}
	}

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := engine.Run(context.Background(), nil); err != nil {
			b.Fatalf("engine.Run: %v", err)
		}
		closed := make(map[*tensor.Tensor]bool, 8)
		for _, v := range engine.Outputs() {
			tt, ok := v.(*tensor.Tensor)
			if !ok || tt == nil || keep[tt] || closed[tt] {
				continue
			}
			closed[tt] = true
			_ = tt.Close()
		}
	}
}
