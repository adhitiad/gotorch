package audio

import (
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// FFT size absurd dan jumlah mel absurd harus ditolak dengan error
// sebelum alokasi buffer/filter/output, bukan panic makeslice.
func TestBughuntSpectrogramHugeParametersRejected(t *testing.T) {
	frames, err := tensor.From(make([]float32, 4), 1, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer frames.Close()
	if _, err := MagnitudeSpectrogram(frames, 1<<62); err == nil {
		t.Fatal("MagnitudeSpectrogram fftSize 2^62 diterima")
	}
	if _, err := MelFilterbank(44100, 2, 1<<62, 0, 0); err == nil {
		t.Fatal("MelFilterbank numMels 2^62 diterima")
	}
	wave, err := tensor.From(make([]float32, 10), 10)
	if err != nil {
		t.Fatal(err)
	}
	defer wave.Close()
	if _, err := MelSpectrogram(wave, 44100, MelOptions{FrameSize: 4, HopSize: 2, NumMels: 1 << 62}); err == nil {
		t.Fatal("MelSpectrogram numMels 2^62 diterima")
	}
	if _, err := MelSpectrogram(wave, 44100, MelOptions{FrameSize: 4, HopSize: 2, NumMels: 4, FFTSize: 1 << 62}); err == nil {
		t.Fatal("MelSpectrogram fftSize 2^62 diterima")
	}
}

// batch*frames*frameSize yang overflow int64 harus ditolak dengan
// error sebelum alokasi, bukan panic makeslice.
func TestBughuntFrameWaveformOverflow(t *testing.T) {
	wave, err := tensor.From(make([]float32, 20), 2, 10)
	if err != nil {
		t.Fatal(err)
	}
	defer wave.Close()
	if _, err := FrameWaveform(wave, 1<<62, 1, true); err == nil {
		t.Fatal("FrameWaveform frameSize 2^62 diterima, want error overflow")
	}
}
