package inference

import (
	"bytes"
	"context"
	"io"
	"testing"

	"github.com/adhitiad/gotorch/src/interop"
)

// BenchmarkT18GGULoadForward mengukur beban load GGUF + forward tunggal
// untuk laporan kesiapan rilis T18.4/T18.5. Metodologi ini mengikuti
// TASK_12 (waktu muat, throughput inferensi, alokasi per operasi).
func BenchmarkT18GGULoadForward(b *testing.B) {
	data := buildT18GGUFWithTokenizer(b)
	reader := io.NewSectionReader(bytes.NewReader(data), 0, int64(len(data)))
	file, err := interop.ParseGGUF(reader, interop.DefaultGGUFLimits())
	if err != nil {
		b.Fatalf("ParseGGUF: %v", err)
	}
	defer file.Close()
	art := artifactFromGGUFFile(b, file)

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		loader, err := NewGGUFModelLoader(art.Clone(), file, LoadOptions{DType: "F32"})
		if err != nil {
			b.Fatalf("NewGGUFModelLoader: %v", err)
		}
		model, err := loader.Load(context.Background())
		if err != nil {
			b.Fatalf("Load: %v", err)
		}
		_, _, err = model.Forward(context.Background(), []int64{0, 1, 2}, nil)
		if err != nil {
			model.Close(context.Background())
			b.Fatalf("Forward: %v", err)
		}
		if err := model.Close(context.Background()); err != nil {
			b.Fatalf("Close: %v", err)
		}
	}
}
