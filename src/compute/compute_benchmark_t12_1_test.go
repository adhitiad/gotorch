package compute

import (
	"context"
	"fmt"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// BenchmarkCPUElementwiseUnary melengkapi matriks elementwise T12.1: operasi
// unary neg/relu/exp/log pada backend yang mendukungnya (reference selalu,
// SIMD hanya contiguous dan di atas cutoff dispatch-nya). Ukuran memakai
// tangga yang sama dengan BenchmarkCPUElementwise biner agar efek cache
// dapat dibandingkan: n=256 (1-2 KiB per tensor, L1), n=4096 (16-32 KiB,
// batas L1/L2), n=65536 (256-512 KiB, L2/L3). Setiap kasus diverifikasi
// terhadap reference Pure Go sebelum timer berjalan.
func BenchmarkCPUElementwiseUnary(b *testing.B) {
	benchmarkEnvironment(b)
	backends := []Backend{NewReferenceCPUBackend()}
	if simd := NewSIMDCPUBackend(); simd != nil {
		backends = append(backends, simd)
	}
	for _, backend := range backends {
		for _, operation := range []string{OpNeg, OpReLU, OpExp, OpLog} {
			seed := 0.0
			if operation == OpLog {
				// Log memerlukan input positif; seed 1 menjaga nilai pada
				// rentang (0.53, 1.47) di seluruh elemen.
				seed = 1
			}
			for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
				for _, layout := range []string{"contiguous", "strided-input"} {
					for _, size := range []int64{256, 4096, 65536} {
						name := fmt.Sprintf("%s/%s/%s/%s/n=%d", backend.Name(), operation, dt, layout, size)
						b.Run(name, func(b *testing.B) {
							var inputMeta tensor.Metadata
							if layout == "contiguous" {
								inputMeta = benchmarkMeta(b, dt, []int64{size}, nil)
							} else {
								inputMeta = benchmarkMeta(b, dt, []int64{size}, []int64{2})
							}
							a := benchmarkArgument(b, inputMeta, seed)
							out := benchmarkOutput(b, dt, size)
							spec := KernelSpec{Operation: operation, DType: dt, Layout: tensor.LayoutContiguous}
							call := Invocation{Inputs: []Argument{a}, Outputs: []Argument{out}}
							if !backend.Supports(spec, call) {
								b.Skip("backend does not support this dtype/layout")
							}
							benchmarkCheckDifferential(b, backend, spec, call.Inputs, out)
							width, _ := dt.Size()
							b.SetBytes(size * width * 2)
							b.ReportAllocs()
							samplePeak, reportPeak := benchPeakHeapBytes(b)
							b.ResetTimer()
							for i := 0; i < b.N; i++ {
								if err := Run(context.Background(), backend, spec, call); err != nil {
									b.Fatal(err)
								}
								samplePeak()
							}
							b.ReportMetric(float64(size)*float64(b.N)/b.Elapsed().Seconds(), "elem/s")
							reportPeak()
						})
					}
				}
			}
		}
	}
}

// BenchmarkCPUTranspose mengukur kernel transpose reference (satu-satunya
// backend yang mendukung OpTranspose hari ini; backend lain melewati
// Supports dan dicatat sebagai tidak mendukung pada matriks dukungan
// T12.1, bukan sebagai angka nol). Tangga shape melintasi batas cache:
// 32x32 (4 KiB f32), 128x128 (64 KiB), 512x512 (1 MiB), ditambah satu
// shape persegi panjang 64x256 dengan pola stride yang sama.
func BenchmarkCPUTranspose(b *testing.B) {
	benchmarkEnvironment(b)
	backend := NewReferenceCPUBackend()
	shapes := []struct{ rows, cols int64 }{
		{32, 32},
		{128, 128},
		{512, 512},
		{64, 256},
	}
	for _, dt := range []dtype.DType{dtype.Float32, dtype.Float64} {
		for _, shape := range shapes {
			name := fmt.Sprintf("%s/transpose/%s/contiguous/shape=%dx%d", backend.Name(), dt, shape.rows, shape.cols)
			b.Run(name, func(b *testing.B) {
				a := benchmarkArgument(b, benchmarkMeta(b, dt, []int64{shape.rows, shape.cols}, nil), 1)
				out := benchmarkOutput(b, dt, shape.cols, shape.rows)
				spec := KernelSpec{Operation: OpTranspose, DType: dt, Layout: tensor.LayoutContiguous, Axes: []int{1, 0}}
				call := Invocation{Inputs: []Argument{a}, Outputs: []Argument{out}}
				if !backend.Supports(spec, call) {
					b.Skip("backend does not support transpose for this shape")
				}
				benchmarkCheckDifferential(b, backend, spec, call.Inputs, out)
				width, _ := dt.Size()
				numel := shape.rows * shape.cols
				b.SetBytes(2 * numel * width)
				b.ReportAllocs()
				samplePeak, reportPeak := benchPeakHeapBytes(b)
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					if err := Run(context.Background(), backend, spec, call); err != nil {
						b.Fatal(err)
					}
					samplePeak()
				}
				b.ReportMetric(float64(numel)*float64(b.N)/b.Elapsed().Seconds(), "elem/s")
				reportPeak()
			})
		}
	}
}

// BenchmarkCPUDispatchOverhead memisahkan biaya pemilihan backend pada
// Registry.Execute (Select + validasi + Supports) dari panggilan backend
// langsung lewat Run, untuk workload yang sama. Ukuran kecil memperlihatkan
// fraksi overhead dispatch; ukuran besar memperlihatkan amortisasinya.
// Waktu kernel/staging identik di kedua jalur, jadi selisih median
// keduanya adalah biaya dispatch registry, bukan klaim speedup kernel.
func BenchmarkCPUDispatchOverhead(b *testing.B) {
	benchmarkEnvironment(b)
	backend := NewReferenceCPUBackend()
	registry := NewRegistry()
	if err := registry.RegisterKernel(KernelIdentity{Name: backend.Name(), Version: 1, Backend: backend.Kind(), Precedence: KernelPrecedenceReference}, backend); err != nil {
		b.Fatal(err)
	}
	ctx := context.Background()
	for _, size := range []int64{256, 65536} {
		dt := dtype.Float32
		a := benchmarkArgument(b, benchmarkMeta(b, dt, []int64{size}, nil), 1)
		bb := benchmarkArgument(b, benchmarkMeta(b, dt, []int64{size}, nil), 2)
		out := benchmarkOutput(b, dt, size)
		spec := KernelSpec{Operation: OpAdd, DType: dt, Layout: tensor.LayoutContiguous}
		call := Invocation{Inputs: []Argument{a, bb}, Outputs: []Argument{out}}
		benchmarkCheckDifferential(b, backend, spec, call.Inputs, out)
		width, _ := dt.Size()
		for _, path := range []string{"direct", "registry"} {
			name := fmt.Sprintf("purego-reference/add/float32/contiguous/n=%d/path=%s", size, path)
			b.Run(name, func(b *testing.B) {
				b.SetBytes(size * width * 3)
				b.ReportAllocs()
				samplePeak, reportPeak := benchPeakHeapBytes(b)
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					var err error
					if path == "direct" {
						err = Run(ctx, backend, spec, call)
					} else {
						err = registry.Execute(ctx, spec, call)
					}
					if err != nil {
						b.Fatal(err)
					}
					samplePeak()
				}
				reportPeak()
			})
		}
	}
}
