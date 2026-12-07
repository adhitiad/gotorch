package vision

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"runtime"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// benchPeakHeapVision menyampling runtime.ReadMemStats().HeapInuse selama
// benchmark dan melaporkannya sebagai metrik peak-heap-bytes (heap global
// proses; hanya comparable dalam run/lingkungan yang sama).
func benchPeakHeapVision(b *testing.B) (sample func(), report func()) {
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

// BenchmarkVisionPreprocessPipeline mengukur pipeline preprocessing gambar
// yang didukung (resize bilinear 128x128 -> 224x224, normalisasi per
// kanal, konversi HWC -> CHW) terpisah dari eksekusi model. Verifikasi
// bentuk dilakukan sekali sebelum timing.
func BenchmarkVisionPreprocessPipeline(b *testing.B) {
	values := make([]float32, 128*128*3)
	for i := range values {
		values[i] = float32(i%251) / 255
	}
	img, err := tensor.From(values, int64(128), int64(128), int64(3))
	if err != nil {
		b.Fatal(err)
	}
	defer img.Close()
	mean := []float64{0.485, 0.456, 0.406}
	std := []float64{0.229, 0.224, 0.225}

	probe, err := ResizeBilinear(img, 224, 224)
	if err != nil {
		b.Fatal(err)
	}
	probeNorm, err := NormalizePerChannel(probe, mean, std)
	if err != nil {
		b.Fatal(err)
	}
	probeCHW, err := ToCHW(probeNorm)
	if err != nil {
		b.Fatal(err)
	}
	if meta, err := probeCHW.Metadata(); err != nil {
		b.Fatal(err)
	} else if dims := meta.Shape().Dims(); len(dims) != 3 || dims[0] != 3 || dims[1] != 224 || dims[2] != 224 {
		b.Fatalf("pipeline output dims = %v, want [3 224 224]", dims)
	}
	_ = probe.Close()
	_ = probeNorm.Close()
	_ = probeCHW.Close()

	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapVision(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		resized, err := ResizeBilinear(img, 224, 224)
		if err != nil {
			b.Fatal(err)
		}
		normalized, err := NormalizePerChannel(resized, mean, std)
		if err != nil {
			b.Fatal(err)
		}
		chw, err := ToCHW(normalized)
		if err != nil {
			b.Fatal(err)
		}
		samplePeak()
		_ = resized.Close()
		_ = normalized.Close()
		_ = chw.Close()
	}
	reportPeak()
}

// BenchmarkVisionDecodeImage mengukur decode PNG (bytes -> tensor HWC)
// sebagai tahap input preprocessing, pada fixture PNG 64x64 yang
// diencode sekali di luar timer dengan encoder stdlib.
func BenchmarkVisionDecodeImage(b *testing.B) {
	img := image.NewNRGBA(image.Rect(0, 0, 64, 64))
	for y := 0; y < 64; y++ {
		for x := 0; x < 64; x++ {
			img.Set(x, y, color.NRGBA{uint8(x * 4), uint8(y * 4), 128, 255})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		b.Fatal(err)
	}
	data := buf.Bytes()
	limits := DefaultLimits()
	probe, info, err := DecodeImageBytes(data, limits)
	if err != nil {
		b.Fatal(err)
	}
	if info.Width != 64 || info.Height != 64 || info.Channels != 3 {
		b.Fatalf("decoded info = %+v, want 64x64x3", info)
	}
	_ = probe.Close()

	b.SetBytes(int64(len(data)))
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapVision(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		decoded, _, err := DecodeImageBytes(data, limits)
		if err != nil {
			b.Fatal(err)
		}
		samplePeak()
		_ = decoded.Close()
	}
	reportPeak()
}
