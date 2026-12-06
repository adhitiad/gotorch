package vision

import (
	"bytes"
	"context"
	"image"
	"image/color"
	"image/png"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

func syntheticPNG(t *testing.T, w, h int) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.Set(x, y, color.NRGBA{uint8(x * 16), uint8(y * 16), 128, 255})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestDecodeImageLimitsAndPreprocess(t *testing.T) {
	data := syntheticPNG(t, 8, 8)
	img, info, err := DecodeImageBytes(data, Limits{})
	if err != nil {
		t.Fatalf("DecodeImageBytes: %v", err)
	}
	defer img.Close()
	if info.Width != 8 || info.Height != 8 || info.Channels != 3 || info.Format != "png" {
		t.Fatalf("info = %+v", info)
	}
	meta, _ := img.Metadata()
	if dims := meta.Shape().Dims(); len(dims) != 3 || dims[0] != 8 || dims[1] != 8 || dims[2] != 3 {
		t.Fatalf("dims = %v, want [8 8 3]", dims)
	}
	// Nilai piksel pertama harus sesuai piksel (0,0) dan (1,0) gambar uji.
	values, err := tensor.Read[float32](img)
	if err != nil {
		t.Fatal(err)
	}
	if values[0] != 0 || values[3] != float32(16)/255 {
		t.Fatalf("first pixels = %v %v", values[0], values[3])
	}
	if _, _, err := DecodeImageBytes(data, Limits{MaxPixels: 10}); err == nil {
		t.Fatal("max pixels must reject 8x8 image")
	}
	if _, _, err := DecodeImageBytes(data, Limits{MaxBytes: 10}); err == nil {
		t.Fatal("max bytes must reject oversized input")
	}
	if _, _, err := DecodeImageBytes([]byte("not an image"), Limits{}); err == nil {
		t.Fatal("garbage input must fail decode")
	}

	resized, err := ResizeBilinear(img, 4, 4)
	if err != nil {
		t.Fatalf("ResizeBilinear: %v", err)
	}
	defer resized.Close()
	rmeta, _ := resized.Metadata()
	if dims := rmeta.Shape().Dims(); dims[0] != 4 || dims[1] != 4 {
		t.Fatalf("resized dims = %v", dims)
	}
	normalized, err := NormalizePerChannel(resized, []float64{0.5, 0.5, 0.5}, []float64{0.5, 0.5, 0.5})
	if err != nil {
		t.Fatalf("Normalize: %v", err)
	}
	defer normalized.Close()
	chw, err := ToCHW(normalized)
	if err != nil {
		t.Fatalf("ToCHW: %v", err)
	}
	defer chw.Close()
	cmeta, _ := chw.Metadata()
	if dims := cmeta.Shape().Dims(); dims[0] != 3 || dims[1] != 4 || dims[2] != 4 {
		t.Fatalf("chw dims = %v, want [3 4 4]", dims)
	}
	back, err := FromCHW(chw)
	if err != nil {
		t.Fatalf("FromCHW: %v", err)
	}
	defer back.Close()
	if _, err := NormalizePerChannel(resized, []float64{0.5}, []float64{0.5, 0.5, 0.5}); err == nil {
		t.Fatal("mean length mismatch must fail")
	}
}

func TestVisionEncoderForward(t *testing.T) {
	cfg := VisionEncoderConfig{
		Height: 16, Width: 16, PatchSize: 4, HiddenDim: 16,
		Layers: 1, QueryHeads: 2, IntermediateDim: 32,
		DType: dtype.Float32, RNG: nn.NewRNG(3),
	}
	if err := cfg.Validate(); err != nil {
		t.Fatalf("Validate: %v", err)
	}
	encoder, err := NewVisionEncoder("vision", cfg)
	if err != nil {
		t.Fatalf("NewVisionEncoder: %v", err)
	}
	defer encoder.Close()
	if encoder.Patch.NumPatches() != 16 {
		t.Fatalf("patches = %d, want 16", encoder.Patch.NumPatches())
	}
	run := func() []float32 {
		tape, err := nn.NewTape()
		if err != nil {
			t.Fatal(err)
		}
		defer tape.Close()
		ctx, err := nn.NewContext(tape)
		if err != nil {
			t.Fatal(err)
		}
		values := make([]float32, 2*3*16*16)
		for i := range values {
			values[i] = float32(i%11) * 0.01
		}
		imgTensor, err := tensor.From(values, int64(2), int64(3), int64(16), int64(16))
		if err != nil {
			t.Fatal(err)
		}
		defer imgTensor.Close()
		input, err := tape.NewVariable(imgTensor, false)
		if err != nil {
			t.Fatal(err)
		}
		output, err := encoder.Forward(ctx, input)
		if err != nil {
			t.Fatalf("Forward: %v", err)
		}
		value, err := output.Value()
		if err != nil {
			t.Fatal(err)
		}
		defer value.Close()
		meta, _ := value.Metadata()
		dims := meta.Shape().Dims()
		if len(dims) != 2 || dims[0] != 2 || dims[1] != 16 {
			t.Fatalf("pooled dims = %v, want [2 16]", dims)
		}
		out, err := tensor.Read[float32](value)
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	first := run()
	second := run()
	for i := range first {
		if first[i] != second[i] {
			t.Fatal("vision forward must be deterministic across tapes")
		}
	}
}

func TestVisionEncoderRejectsBadConfigs(t *testing.T) {
	base := VisionEncoderConfig{
		Height: 15, Width: 16, PatchSize: 4, HiddenDim: 16,
		Layers: 1, QueryHeads: 2, DType: dtype.Float32,
	}
	if err := base.Validate(); err == nil {
		t.Fatal("image not divisible by patch size must fail")
	}
	base.Height = 16
	base.QueryHeads = 3 // 16 % 3 != 0
	if err := base.Validate(); err == nil {
		t.Fatal("hidden not divisible by heads must fail")
	}
	_ = context.Background
}
