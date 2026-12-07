package data

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"image"
	"image/color"
	"image/png"
	"math"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func makeTestImage() *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, 4, 2))
	for y := 0; y < 2; y++ {
		for x := 0; x < 4; x++ {
			img.Set(x, y, color.RGBA{R: uint8(x * 60), G: uint8(y * 100), B: 30, A: 255})
		}
	}
	return img
}

func TestPreprocessImage(t *testing.T) {
	img := makeTestImage()
	sample, err := PreprocessImage(context.Background(), img, ImagePreprocessOptions{})
	if err != nil {
		t.Fatalf("PreprocessImage: %v", err)
	}
	pixels, _ := sample.Value("pixels")
	values := pixels.([]float32)
	if len(values) != 4*2*3 {
		t.Fatalf("pixels len = %d, want 24", len(values))
	}
	if values[0] != 0 || values[1] != 0 || values[2] != 30 {
		t.Fatalf("piksel (0,0) = %v, want [0 0 30]", values[:3])
	}
	if values[3] != 60 {
		t.Fatalf("piksel (1,0) R = %v, want 60", values[3])
	}
	if width, _ := sample.Value("image_width"); width != int64(4) {
		t.Fatalf("image_width = %v", width)
	}

}

func TestPreprocessImageVariants(t *testing.T) {
	img := makeTestImage()

	unit, err := PreprocessImage(context.Background(), img, ImagePreprocessOptions{ToUnitRange: true})
	if err != nil {
		t.Fatalf("PreprocessImage unit: %v", err)
	}
	unitPixels, _ := unit.Value("pixels")
	uv := unitPixels.([]float32)
	if uv[3] < 0.23 || uv[3] > 0.24 { // 60/255
		t.Fatalf("nilai unit x=1 R = %v, want ~0.235", uv[3])
	}

	gray, err := PreprocessImage(context.Background(), img, ImagePreprocessOptions{Grayscale: true})
	if err != nil {
		t.Fatalf("PreprocessImage gray: %v", err)
	}
	grayPixels, _ := gray.Value("pixels")
	if len(grayPixels.([]float32)) != 8 {
		t.Fatalf("gray pixels len = %d, want 8", len(grayPixels.([]float32)))
	}
	if mode, _ := gray.Value("image_mode"); mode != "gray" {
		t.Fatalf("mode = %v, want gray", mode)
	}

	resized, err := PreprocessImage(context.Background(), img, ImagePreprocessOptions{Width: 2, Height: 1})
	if err != nil {
		t.Fatalf("PreprocessImage resize: %v", err)
	}
	rp, _ := resized.Value("pixels")
	resizedValues := rp.([]float32)
	if len(resizedValues) != 6 {
		t.Fatalf("resized len = %d, want 6", len(resizedValues))
	}
	// Nearest neighbor: dst x=0 -> src x=0 (R=0), dst x=1 -> src x=2 (R=120).
	if resizedValues[0] != 0 || resizedValues[3] != 120 {
		t.Fatalf("resize NN = %v, want R [0 120]", resizedValues)
	}

	cropped, err := PreprocessImage(context.Background(), img, ImagePreprocessOptions{CropWidth: 2, CropHeight: 1})
	if err != nil {
		t.Fatalf("PreprocessImage crop: %v", err)
	}
	cp, _ := cropped.Value("pixels")
	croppedValues := cp.([]float32)
	// Center crop 2x1 from 4x2: x offset 1, y offset 0 (integer division 1/2=0).
	if croppedValues[0] != 60 {
		t.Fatalf("crop piksel pertama R = %v, want 60 (src x=1)", croppedValues[0])
	}

	if _, err := PreprocessImage(context.Background(), img, ImagePreprocessOptions{CropWidth: 2}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("crop hanya satu dimensi = %v, want ErrInvalidArgument", err)
	}
	if _, err := PreprocessImage(context.Background(), img, ImagePreprocessOptions{CropWidth: 99, CropHeight: 1}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("crop melebihi sumber = %v, want ErrInvalidArgument", err)
	}
	if _, err := PreprocessImage(context.Background(), nil, ImagePreprocessOptions{}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("gambar nil = %v, want ErrInvalidArgument", err)
	}
}

func TestDecodeImageLimits(t *testing.T) {
	var buf bytes.Buffer
	if err := png.Encode(&buf, makeTestImage()); err != nil {
		t.Fatalf("png.Encode: %v", err)
	}
	img, err := DecodeImage(&buf, ImageDecodeOptions{})
	if err != nil {
		t.Fatalf("DecodeImage: %v", err)
	}
	if img.Bounds().Dx() != 4 || img.Bounds().Dy() != 2 {
		t.Fatalf("dims decode = %v", img.Bounds())
	}
	buf.Reset()
	if err := png.Encode(&buf, makeTestImage()); err != nil {
		t.Fatal(err)
	}
	if _, err := DecodeImage(&buf, ImageDecodeOptions{MaxPixels: 4}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("MaxPixels = %v, want ErrInvalidArgument", err)
	}
	buf.Reset()
	if err := png.Encode(&buf, makeTestImage()); err != nil {
		t.Fatal(err)
	}
	if _, err := DecodeImage(&buf, ImageDecodeOptions{MaxBytes: 10}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("MaxBytes = %v, want ErrInvalidArgument", err)
	}
	if _, err := DecodeImage(bytes.NewReader([]byte("bukan gambar")), ImageDecodeOptions{}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("bukan gambar = %v, want ErrInvalidArgument", err)
	}
}

func makeWAV(t *testing.T, sampleRate, channels int, samples []int16) []byte {
	t.Helper()
	var buf bytes.Buffer
	dataSize := len(samples) * 2
	buf.WriteString("RIFF")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(36+dataSize))
	buf.WriteString("WAVEfmt ")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(16))
	_ = binary.Write(&buf, binary.LittleEndian, uint16(1))
	_ = binary.Write(&buf, binary.LittleEndian, uint16(channels))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(sampleRate))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(sampleRate*channels*2))
	_ = binary.Write(&buf, binary.LittleEndian, uint16(channels*2))
	_ = binary.Write(&buf, binary.LittleEndian, uint16(16))
	buf.WriteString("data")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(dataSize))
	for _, sample := range samples {
		_ = binary.Write(&buf, binary.LittleEndian, sample)
	}
	return buf.Bytes()
}

func TestDecodeWAVAndResample(t *testing.T) {
	wav := makeWAV(t, 8000, 1, []int16{0, 16384, -32768, 8192})
	data, err := DecodeWAV(bytes.NewReader(wav), AudioDecodeOptions{})
	if err != nil {
		t.Fatalf("DecodeWAV: %v", err)
	}
	if data.SampleRate != 8000 || data.Channels != 1 || data.Frames() != 4 {
		t.Fatalf("header = rate %d ch %d frames %d", data.SampleRate, data.Channels, data.Frames())
	}
	want := []float32{0, 0.5, -1, 0.25}
	for i := range want {
		if math.Abs(float64(data.Samples[i]-want[i])) > 1e-6 {
			t.Fatalf("sample %d = %v, want %v", i, data.Samples[i], want[i])
		}
	}

	up, err := ResampleAudio(data, 16000)
	if err != nil {
		t.Fatalf("ResampleAudio: %v", err)
	}
	if up.Frames() != 8 || up.SampleRate != 16000 {
		t.Fatalf("resampled frames/rate = %d/%d, want 8/16000", up.Frames(), up.SampleRate)
	}
	if math.Abs(float64(up.Samples[0])) > 1e-6 || math.Abs(float64(up.Samples[7])-0.25) > 1e-6 {
		t.Fatalf("endpoint resample = %v ... %v", up.Samples[0], up.Samples[7])
	}

	if _, err := DecodeWAV(bytes.NewReader(wav), AudioDecodeOptions{MaxFrames: 2}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("MaxFrames = %v, want ErrInvalidArgument", err)
	}
	if _, err := DecodeWAV(bytes.NewReader([]byte("bukan wav sama sekali")), AudioDecodeOptions{}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("bukan wav = %v, want ErrInvalidArgument", err)
	}
	if _, err := ResampleAudio(data, 0); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("target rate 0 = %v, want ErrInvalidArgument", err)
	}
}

func TestSegmentAudioAndFeatures(t *testing.T) {
	samples := make([]float32, 10)
	for i := range samples {
		samples[i] = float32(i) / 10
	}
	data := AudioData{SampleRate: 100, Channels: 1, Samples: samples}
	segments, err := SegmentAudio(data, 4, 4, false)
	if err != nil {
		t.Fatalf("SegmentAudio: %v", err)
	}
	if len(segments) != 2 {
		t.Fatalf("segmen tanpa pad = %d, want 2 (parsial terakhir dibuang)", len(segments))
	}
	padded, err := SegmentAudio(data, 4, 4, true)
	if err != nil {
		t.Fatalf("SegmentAudio pad: %v", err)
	}
	if len(padded) != 3 || len(padded[2].Samples) != 4 || padded[2].Samples[3] != 0 {
		t.Fatalf("segmen pad terakhir = %v", padded[2].Samples)
	}
	if padded[2].StartFrame != 8 {
		t.Fatalf("StartFrame segmen terakhir = %d, want 8", padded[2].StartFrame)
	}

	seg := AudioSegment{StartFrame: 100, SampleRate: 100, Channels: 1, Samples: []float32{0, 0.5, -0.5, 1}}
	features, err := AudioFeatures(seg)
	if err != nil {
		t.Fatalf("AudioFeatures: %v", err)
	}
	rms, _ := features.Value("rms")
	if math.Abs(rms.(float64)-math.Sqrt(0.375)) > 1e-9 {
		t.Fatalf("rms = %v, want sqrt(0.375)", rms)
	}
	if peak, _ := features.Value("peak"); peak != float64(1) {
		t.Fatalf("peak = %v, want 1", peak)
	}
	if zcr, _ := features.Value("zero_crossing_rate"); math.Abs(zcr.(float64)-2.0/3.0) > 1e-9 {
		t.Fatalf("zcr = %v, want 2/3", zcr)
	}
	if start, _ := features.Value("start_time_seconds"); start != float64(1) {
		t.Fatalf("start_time_seconds = %v, want 1", start)
	}
	if _, err := SegmentAudio(data, 0, 0, false); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("segmentFrames 0 = %v, want ErrInvalidArgument", err)
	}
}

func TestLoadFrameSequenceAndSampling(t *testing.T) {
	dir := filepath.Join("testdata", "multimodal", "frames")
	frames, err := LoadFrameSequence(context.Background(), dir, FrameSequenceOptions{FPS: 2})
	if err != nil {
		t.Fatalf("LoadFrameSequence: %v", err)
	}
	if len(frames) != 3 {
		t.Fatalf("frames = %d, want 3", len(frames))
	}
	for i, frame := range frames {
		wantTs := int64(i) * 500
		if frame.TimestampMillis != wantTs {
			t.Fatalf("frame %d timestamp = %d, want %d (FPS 2)", i, frame.TimestampMillis, wantTs)
		}
	}
	sampled, err := SampleFrames(frames, 2, 0)
	if err != nil {
		t.Fatalf("SampleFrames: %v", err)
	}
	if len(sampled) != 2 || sampled[1].TimestampMillis != 1000 {
		t.Fatalf("sampled = %d frame ts terakhir %v", len(sampled), sampled)
	}
	if _, err := LoadFrameSequence(context.Background(), dir, FrameSequenceOptions{MaxFrames: 2}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("MaxFrames terlampaui = %v, want ErrInvalidArgument", err)
	}

	samples, err := FramesToSamples(context.Background(), sampled, ImagePreprocessOptions{})
	if err != nil {
		t.Fatalf("FramesToSamples: %v", err)
	}
	if len(samples) != 2 {
		t.Fatalf("samples = %d, want 2", len(samples))
	}
	if ts, _ := samples[1].Value("timestamp_ms"); ts != int64(1000) {
		t.Fatalf("timestamp_ms sampel kedua = %v, want 1000", ts)
	}
	if idx, _ := samples[1].Value("frame_index"); idx != int64(1) {
		t.Fatalf("frame_index sampel kedua = %v, want 1 (indeks dalam urutan tersampel)", idx)
	}
	// Frame pertama tersampel adalah frame merah fixture.
	pixels, _ := samples[0].Value("pixels")
	first := pixels.([]float32)
	if first[0] != 255 || first[1] != 0 || first[2] != 0 {
		t.Fatalf("piksel frame merah = %v, want [255 0 0 ...]", first[:3])
	}
}
