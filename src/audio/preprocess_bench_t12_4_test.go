package audio

import (
	"math"
	"runtime"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// benchPeakHeapAudio menyampling runtime.ReadMemStats().HeapInuse selama
// benchmark dan melaporkannya sebagai metrik peak-heap-bytes (heap global
// proses; hanya comparable dalam run/lingkungan yang sama).
func benchPeakHeapAudio(b *testing.B) (sample func(), report func()) {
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

// benchSineWave membuat satu detik gelombang sinus 440 Hz pada sampleRate.
func benchSineWave(b *testing.B, sampleRate int64, seconds int) *tensor.Tensor {
	b.Helper()
	n := int(sampleRate) * seconds
	values := make([]float32, n)
	for i := range values {
		values[i] = float32(math.Sin(2 * math.Pi * 440 * float64(i) / float64(sampleRate)))
	}
	tt, err := tensor.From(values, int64(n))
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = tt.Close() })
	return tt
}

// BenchmarkAudioMelSpectrogram mengukur ekstraksi fitur mel (framing +
// windowing + FFT + filterbank) pada 1 detik audio 16 kHz, terpisah dari
// eksekusi model audio.
func BenchmarkAudioMelSpectrogram(b *testing.B) {
	wave := benchSineWave(b, 16000, 1)
	opts := MelOptions{FrameSize: 400, HopSize: 160, NumMels: 40, Window: "hann"}
	probe, err := MelSpectrogram(wave, 16000, opts)
	if err != nil {
		b.Fatal(err)
	}
	if meta, err := probe.Metadata(); err != nil {
		b.Fatal(err)
	} else if numel, err := meta.Numel(); err != nil || numel == 0 {
		b.Fatalf("mel spectrogram output numel=%d err=%v", numel, err)
	}
	_ = probe.Close()

	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapAudio(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, err := MelSpectrogram(wave, 16000, opts)
		if err != nil {
			b.Fatal(err)
		}
		samplePeak()
		_ = out.Close()
	}
	reportPeak()
}

// BenchmarkAudioResampleLinear mengukur resampling linear 16 kHz -> 8 kHz
// pada 1 detik audio sebagai tahap preprocessing terpisah.
func BenchmarkAudioResampleLinear(b *testing.B) {
	wave := benchSineWave(b, 16000, 1)
	probe, err := ResampleLinear(wave, 16000, 8000)
	if err != nil {
		b.Fatal(err)
	}
	if meta, err := probe.Metadata(); err != nil {
		b.Fatal(err)
	} else if got, err := meta.Numel(); err != nil || got != 8000 {
		b.Fatalf("resampled numel = %d err=%v, want 8000", got, err)
	}
	_ = probe.Close()

	b.SetBytes(int64(16000 * 4))
	b.ReportAllocs()
	samplePeak, reportPeak := benchPeakHeapAudio(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, err := ResampleLinear(wave, 16000, 8000)
		if err != nil {
			b.Fatal(err)
		}
		samplePeak()
		_ = out.Close()
	}
	reportPeak()
}
