package audio

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

func writeWAV(t *testing.T, sampleRate int64, channels int64, samples []int16) []byte {
	t.Helper()
	var buf bytes.Buffer
	dataSize := int32(len(samples) * 2)
	write := func(v interface{}) { _ = binary.Write(&buf, binary.LittleEndian, v) }
	buf.WriteString("RIFF")
	write(dataSize + 36)
	buf.WriteString("WAVE")
	buf.WriteString("fmt ")
	write(int32(16))
	write(int16(1)) // PCM
	write(int16(channels))
	write(int32(sampleRate))
	write(int32(sampleRate) * int32(channels) * 2)
	write(int16(channels * 2))
	write(int16(16))
	buf.WriteString("data")
	write(dataSize)
	for _, s := range samples {
		write(s)
	}
	return buf.Bytes()
}

func sineSamples(n int, freq, sampleRate float64) []int16 {
	out := make([]int16, n)
	for i := range out {
		out[i] = int16(0.5 * 32767 * math.Sin(2*math.Pi*freq*float64(i)/sampleRate))
	}
	return out
}

func TestDecodeWAVMonoAndLimits(t *testing.T) {
	samples := sineSamples(800, 440, 8000)
	data := writeWAV(t, 8000, 1, samples)
	wave, info, err := DecodeWAVBytes(data, WavLimits{})
	if err != nil {
		t.Fatalf("DecodeWAVBytes: %v", err)
	}
	defer wave.Close()
	if info.SampleRate != 8000 || info.Channels != 1 || info.NumSamples != 800 {
		t.Fatalf("info = %+v", info)
	}
	values, err := tensor.Read[float32](wave)
	if err != nil {
		t.Fatal(err)
	}
	if len(values) != 800 {
		t.Fatalf("values = %d", len(values))
	}
	// Sampel ke-10 (mendekati puncak perempat periode gelombang 440Hz@8k:
	// periode ~18.18 sampel) harus jauh dari nol hanya sebagai sanity
	// rentang; nilai absolut maksimal <= 0.5+eps.
	maxAbs := 0.0
	for _, v := range values {
		if math.Abs(float64(v)) > maxAbs {
			maxAbs = math.Abs(float64(v))
		}
	}
	if maxAbs > 0.51 || maxAbs < 0.4 {
		t.Fatalf("maxAbs = %v, want ~0.5", maxAbs)
	}
	if _, _, err := DecodeWAVBytes(data, WavLimits{MaxSamples: 100}); err == nil {
		t.Fatal("sample limit must reject")
	}
	if _, _, err := DecodeWAVBytes(data[:20], WavLimits{}); err == nil {
		t.Fatal("truncated WAV must fail")
	}
	if _, _, err := DecodeWAVBytes([]byte("RIFFxxxxWAVEfmt bad"), WavLimits{}); err == nil {
		t.Fatal("malformed WAV must fail")
	}
}

func TestResampleAndFrame(t *testing.T) {
	wave, err := tensor.From([]float32{0, 1, 0, -1}, int64(4))
	if err != nil {
		t.Fatal(err)
	}
	defer wave.Close()
	up, err := ResampleLinear(wave, 4000, 8000)
	if err != nil {
		t.Fatalf("ResampleLinear: %v", err)
	}
	defer up.Close()
	meta, _ := up.Metadata()
	if dims := meta.Shape().Dims(); len(dims) != 1 || dims[0] != 8 {
		t.Fatalf("resampled dims = %v, want [8]", dims)
	}
	values, _ := tensor.Read[float32](up)
	if math.Abs(float64(values[1])-0.5) > 1e-6 {
		t.Fatalf("upsampled midpoint = %v, want 0.5", values[1])
	}
	if _, err := ResampleLinear(wave, 0, 8000); err == nil {
		t.Fatal("zero from-rate must fail")
	}

	frames, err := FrameWaveform(wave, 2, 1, false)
	if err != nil {
		t.Fatalf("FrameWaveform: %v", err)
	}
	defer frames.Close()
	fmeta, _ := frames.Metadata()
	if dims := fmeta.Shape().Dims(); len(dims) != 3 || dims[0] != 1 || dims[1] != 3 || dims[2] != 2 {
		t.Fatalf("frame dims = %v, want [1 3 2]", dims)
	}
	window, err := HannWindow(4, true)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(window[0]) > 1e-9 || math.Abs(window[2]-1) > 1e-9 {
		t.Fatalf("hann periodic window = %v", window)
	}
}

func TestMelSpectrogramAndEncoder(t *testing.T) {
	samples := sineSamples(4000, 440, 8000)
	data := writeWAV(t, 8000, 1, samples)
	wave, _, err := DecodeWAVBytes(data, WavLimits{})
	if err != nil {
		t.Fatal(err)
	}
	defer wave.Close()
	opts := MelOptions{FrameSize: 256, HopSize: 128, NumMels: 8, Window: "hann"}
	mel, err := MelSpectrogram(wave, 8000, opts)
	if err != nil {
		t.Fatalf("MelSpectrogram: %v", err)
	}
	defer mel.Close()
	meta, _ := mel.Metadata()
	dims := meta.Shape().Dims()
	// Frame dengan padding: 1 + ceil((4000-256)/128) = 31.
	if len(dims) != 3 || dims[0] != 1 || dims[1] != 31 || dims[2] != 8 {
		t.Fatalf("mel dims = %v, want [1 31 8]", dims)
	}
	values, err := tensor.Read[float32](mel)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range values {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || v < 0 {
			t.Fatalf("mel[%d] invalid: %v", i, v)
		}
	}
	// Energi harus terpusat: bin mel dengan nilai maksimum ada.
	maxV := float32(0)
	for _, v := range values {
		if v > maxV {
			maxV = v
		}
	}
	if maxV <= 0 {
		t.Fatal("mel energy must be positive for a sine wave")
	}

	encoder, err := NewAudioEncoder("audio", AudioEncoderConfig{
		NumMels: 8, MaxFrames: 64, HiddenDim: 16, Layers: 1,
		QueryHeads: 2, IntermediateDim: 32, DType: dtype.Float32, RNG: nn.NewRNG(2),
	})
	if err != nil {
		t.Fatalf("NewAudioEncoder: %v", err)
	}
	defer encoder.Close()
	tape, err := nn.NewTape()
	if err != nil {
		t.Fatal(err)
	}
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	input, err := tape.NewVariable(mel, false)
	if err != nil {
		t.Fatal(err)
	}
	output, err := encoder.Forward(ctx, input)
	if err != nil {
		t.Fatalf("AudioEncoder.Forward: %v", err)
	}
	outValue, err := output.Value()
	if err != nil {
		t.Fatal(err)
	}
	defer outValue.Close()
	outMeta, _ := outValue.Metadata()
	if odims := outMeta.Shape().Dims(); len(odims) != 2 || odims[0] != 1 || odims[1] != 16 {
		t.Fatalf("pooled dims = %v, want [1 16]", odims)
	}
}

func TestMagnitudeSpectrogramPureTonePeak(t *testing.T) {
	// Frame berisi satu periode penuh sinus pada bin FFT ke-4 (fftSize 64,
	// frekuensi tepat pada bin): magnitudo puncak harus di bin 4.
	frameSize := int64(64)
	values := make([]float32, frameSize)
	for i := range values {
		values[i] = float32(math.Sin(2 * math.Pi * 4 * float64(i) / float64(frameSize)))
	}
	frames, err := tensor.From(values, int64(1), frameSize)
	if err != nil {
		t.Fatal(err)
	}
	defer frames.Close()
	mag, err := MagnitudeSpectrogram(frames, 64)
	if err != nil {
		t.Fatalf("MagnitudeSpectrogram: %v", err)
	}
	defer mag.Close()
	out, err := tensor.Read[float32](mag)
	if err != nil {
		t.Fatal(err)
	}
	peak := 0
	for i, v := range out {
		if v > out[peak] {
			peak = i
		}
	}
	if peak != 4 {
		t.Fatalf("peak bin = %d, want 4 (values=%v)", peak, out)
	}
}

// TestDecodeWAVMaxInt64Limit membuktikan MaxBytes=math.MaxInt64 tidak
// overflow pada LimitReader (MaxBytes+1): decode reader berhasil.
// Sebelumnya +1 wrap negatif sehingga semua decode gagal terbaca kosong.
func TestDecodeWAVMaxInt64Limit(t *testing.T) {
	data := writeWAV(t, 8000, 1, []int16{0, 1000, -1000})
	out, info, err := DecodeWAV(bytes.NewReader(data), WavLimits{MaxBytes: math.MaxInt64, MaxSamples: math.MaxInt64})
	if err != nil {
		t.Fatalf("DecodeWAV MaxInt64 limit: %v", err)
	}
	defer out.Close()
	if info.NumSamples != 3 {
		t.Fatalf("NumSamples=%d, want 3", info.NumSamples)
	}
}
