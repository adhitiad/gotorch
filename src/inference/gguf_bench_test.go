package inference

import (
	"context"
	"runtime"
	"testing"

	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Benchmark terpisah untuk T15.5: startup (load), cold open+parse, dan
// warm forward diukur terpisah. "Cold" di sini berarti file dibuka dan
// di-parse segar setiap iterasi; page cache OS dapat menghangat antar
// iterasi, jadi angka ini bukan jaminan cold-cache absolut. MemStats.Sys
// dilaporkan sebagai proksi pertumbuhan memori yang diperoleh dari OS.

func BenchmarkGGUFLoadStartup(b *testing.B) {
	art, path := writeMinimalGGUFForLazyTest(b)
	var before runtime.MemStats
	runtime.ReadMemStats(&before)
	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
		if err != nil {
			b.Fatal(err)
		}
		loader, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32"})
		if err != nil {
			b.Fatal(err)
		}
		model, err := loader.Load(context.Background())
		if err != nil {
			b.Fatal(err)
		}
		if err := model.Close(context.Background()); err != nil {
			b.Fatal(err)
		}
	}
	var after runtime.MemStats
	runtime.ReadMemStats(&after)
	if b.N > 0 {
		b.ReportMetric(float64(after.Sys-before.Sys)/float64(b.N), "sys_delta_bytes/op")
	}
}

func BenchmarkGGUFOpenParseCold(b *testing.B) {
	_, path := writeMinimalGGUFForLazyTest(b)
	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
		if err != nil {
			b.Fatal(err)
		}
		if err := file.Close(); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkGGUFForwardWarm(b *testing.B) {
	art, path := writeMinimalGGUFForLazyTest(b)
	file, err := interop.ParseGGUFFile(path, interop.DefaultGGUFLimits())
	if err != nil {
		b.Fatal(err)
	}
	defer file.Close()
	loader, err := NewGGUFModelLoader(art, file, LoadOptions{DType: "F32"})
	if err != nil {
		b.Fatal(err)
	}
	model, err := loader.Load(context.Background())
	if err != nil {
		b.Fatal(err)
	}
	defer model.Close(context.Background())

	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		outRaw, _, err := model.Forward(context.Background(), []int64{0, 1, 2}, nil)
		if err != nil {
			b.Fatal(err)
		}
		if out, ok := outRaw.(*tensor.Tensor); ok {
			_ = out.Close()
		}
	}
}
