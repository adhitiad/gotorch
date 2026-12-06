package multimodal

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"math"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/audio"
	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
	"github.com/adhitiad/gotorch/src/vision"
)

func tapeVar(t *testing.T, tape *autograd.Tape, value *tensor.Tensor) *autograd.Variable {
	t.Helper()
	v, err := tape.NewVariable(value, false)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func TestModalityProjectorAndFusion(t *testing.T) {
	proj, err := NewModalityProjector("img_proj", ModalityProjectorConfig{InDim: 16, OutDim: 12, Modality: ModalityImage, DType: dtype.Float32, RNG: nn.NewRNG(4)})
	if err != nil {
		t.Fatalf("NewModalityProjector: %v", err)
	}
	defer proj.Close()
	if proj.Modality != ModalityImage || proj.OutputDim() != 12 {
		t.Fatalf("projector meta wrong: %+v", proj.Modality)
	}
	tape, err := nn.NewTape()
	if err != nil {
		t.Fatal(err)
	}
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	inputValues := make([]float32, 2*16)
	for i := range inputValues {
		inputValues[i] = float32(i%5) * 0.1
	}
	inputTensor, err := tensor.From(inputValues, int64(2), int64(16))
	if err != nil {
		t.Fatal(err)
	}
	defer inputTensor.Close()
	projected, err := proj.Forward(ctx, tapeVar(t, tape, inputTensor))
	if err != nil {
		t.Fatalf("projector forward: %v", err)
	}
	pv, _ := projected.Value()
	defer pv.Close()
	pm, _ := pv.Metadata()
	if dims := pm.Shape().Dims(); len(dims) != 2 || dims[0] != 2 || dims[1] != 12 {
		t.Fatalf("projected dims = %v", dims)
	}

	fusion, err := NewFusionBlock("fusion", FusionBlockConfig{
		HiddenDim: 16, QueryHeads: 2, KeyValueHeads: 1, HeadDim: 8,
		IntermediateDim: 32, Norm: "rms", FeedForward: "swiglu",
		DType: dtype.Float32, RNG: nn.NewRNG(6),
	})
	if err != nil {
		t.Fatalf("NewFusionBlock: %v", err)
	}
	defer fusion.Close()
	mk := func(n int) *autograd.Variable {
		vals := make([]float32, n*16)
		for i := range vals {
			vals[i] = float32(i%7) * 0.05
		}
		tt, err := tensor.From(vals, int64(1), int64(n), int64(16))
		if err != nil {
			t.Fatal(err)
		}
		defer tt.Close()
		return tapeVar(t, tape, tt)
	}
	out, err := fusion.Forward(ctx, mk(4), mk(3), nil, nil)
	if err != nil {
		t.Fatalf("FusionBlock.Forward: %v", err)
	}
	ov, _ := out.Value()
	defer ov.Close()
	om, _ := ov.Metadata()
	if dims := om.Shape().Dims(); len(dims) != 3 || dims[0] != 1 || dims[1] != 4 || dims[2] != 16 {
		t.Fatalf("fusion dims = %v, want [1 4 16]", dims)
	}
}

func tinyTextEncoder(t *testing.T) *transformer.EncoderModel {
	desc, ok := transformer.LookupArchitecture("encoder", 0)
	if !ok {
		t.Fatal("encoder descriptor missing")
	}
	model, err := transformer.NewEncoderModel("text", desc, transformer.ModelConfig{
		VocabularySize: 20, HiddenDim: 16, Layers: 1, QueryHeads: 2,
		IntermediateDim: 32, MaxSeqLen: 32, DType: dtype.Float32, RNG: nn.NewRNG(8),
	})
	if err != nil {
		t.Fatal(err)
	}
	return model
}

func TestTextImageScorerEndToEnd(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 16, 16))
	for y := 0; y < 16; y++ {
		for x := 0; x < 16; x++ {
			img.Set(x, y, color.NRGBA{uint8(x * 16), uint8(y * 16), 99, 255})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	decoded, info, err := vision.DecodeImageBytes(buf.Bytes(), vision.Limits{})
	if err != nil {
		t.Fatalf("DecodeImageBytes: %v", err)
	}
	defer decoded.Close()
	if info.Width != 16 || info.Height != 16 {
		t.Fatalf("info = %+v", info)
	}
	chw, err := vision.ToCHW(decoded)
	if err != nil {
		t.Fatal(err)
	}
	defer chw.Close()
	batch, err := vision.StackCHW([]*tensor.Tensor{chw, chw})
	if err != nil {
		t.Fatal(err)
	}
	defer batch.Close()

	visionEnc, err := vision.NewVisionEncoder("vision", vision.VisionEncoderConfig{
		Height: 16, Width: 16, PatchSize: 4, HiddenDim: 16, Layers: 1,
		QueryHeads: 2, IntermediateDim: 32, DType: dtype.Float32, RNG: nn.NewRNG(3),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer visionEnc.Close()
	textEnc := tinyTextEncoder(t)
	defer textEnc.Close()
	imageProj, err := NewModalityProjector("image_proj", ModalityProjectorConfig{InDim: 16, OutDim: 12, Modality: ModalityImage, DType: dtype.Float32, RNG: nn.NewRNG(4)})
	if err != nil {
		t.Fatal(err)
	}
	defer imageProj.Close()
	textProj, err := NewModalityProjector("text_proj", ModalityProjectorConfig{InDim: 16, OutDim: 12, Modality: ModalityText, DType: dtype.Float32, RNG: nn.NewRNG(5)})
	if err != nil {
		t.Fatal(err)
	}
	defer textProj.Close()
	scorer := &TextImageScorer{Images: visionEnc, Text: textEnc, ImageProj: imageProj, TextProj: textProj}

	run := func() [][]float64 {
		tape, err := nn.NewTape()
		if err != nil {
			t.Fatal(err)
		}
		defer tape.Close()
		ctx, err := nn.NewContext(tape)
		if err != nil {
			t.Fatal(err)
		}
		tokenTensor, err := tensor.From([]int64{1, 2, 3, 4, 5, 6, 7, 8}, int64(2), int64(4))
		if err != nil {
			t.Fatal(err)
		}
		defer tokenTensor.Close()
		scores, err := scorer.Score(ctx, tapeVar(t, tape, batch), tapeVar(t, tape, tokenTensor))
		if err != nil {
			t.Fatalf("Score: %v", err)
		}
		return scores
	}
	scores := run()
	if len(scores) != 2 || len(scores[0]) != 2 {
		t.Fatalf("scores shape = %d x %d, want 2x2", len(scores), len(scores[0]))
	}
	for i := range scores {
		for j := range scores[i] {
			if math.IsNaN(scores[i][j]) || math.IsInf(scores[i][j], 0) {
				t.Fatalf("non-finite score at %d,%d", i, j)
			}
		}
	}
	again := run()
	for i := range scores {
		for j := range scores[i] {
			if scores[i][j] != again[i][j] {
				t.Fatal("scorer must be deterministic for identical inputs")
			}
		}
	}
}

func TestSampleVideoFramesAndBounds(t *testing.T) {
	frames := make([]float32, 6*2*2*3)
	for i := range frames {
		frames[i] = float32(i)
	}
	src, err := tensor.From(frames, int64(6), int64(2), int64(2), int64(3))
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	sampled, stamps, err := SampleVideoFrames(src, VideoInfo{FPS: 30, FrameCount: 6, Width: 2, Height: 2}, 10, 10)
	if err != nil {
		t.Fatalf("SampleVideoFrames: %v", err)
	}
	defer sampled.Close()
	meta, _ := sampled.Metadata()
	if dims := meta.Shape().Dims(); len(dims) != 4 || dims[0] != 2 {
		t.Fatalf("sampled dims = %v, want [2 2 2 3]", dims)
	}
	if len(stamps) != 2 || stamps[0].Start != 0 || stamps[1].Start != 100*time.Millisecond {
		t.Fatalf("timestamps = %v", stamps)
	}
	if _, _, err := SampleVideoFrames(src, VideoInfo{FPS: 30, FrameCount: 6}, 10, 1); err == nil {
		t.Fatal("maxFrames bound must reject oversampling")
	}
	if _, _, err := SampleVideoFrames(src, VideoInfo{FPS: 0}, 10, 10); err == nil {
		t.Fatal("zero FPS must fail")
	}
	values, err := tensor.Read[float32](sampled)
	if err != nil {
		t.Fatal(err)
	}
	// Frame terakhir yang terpilih adalah frame indeks 3: nilai pertamanya 3*12.
	if values[12] != 36 {
		t.Fatalf("second sampled frame first value = %v, want 36", values[12])
	}
}

func TestModalitySequenceValidation(t *testing.T) {
	feats, err := tensor.From([]float32{1, 2, 3, 4}, int64(2), int64(2))
	if err != nil {
		t.Fatal(err)
	}
	defer feats.Close()
	seq := ModalitySequence{
		Modality: ModalityAudio, Features: feats,
		Timestamps:   []Timestamp{{Start: 0, End: 100 * time.Millisecond}, {Start: 100 * time.Millisecond, End: 200 * time.Millisecond}},
		SampleRateHz: 8000,
	}
	if err := seq.Validate(2); err != nil {
		t.Fatalf("valid sequence rejected: %v", err)
	}
	seq.Timestamps = seq.Timestamps[:1]
	if err := seq.Validate(2); err == nil {
		t.Fatal("timestamp count mismatch must fail")
	}
	seq.Modality = "hologram"
	if err := seq.Validate(2); err == nil {
		t.Fatal("unknown modality must fail")
	}
}

func TestTextAudioScorerEndToEnd(t *testing.T) {
	// Waveform dua nada pada batch 2, langsung ke mel spectrogram.
	batchValues := make([]float32, 2*800)
	for i := 0; i < 800; i++ {
		batchValues[i] = float32(0.5 * math.Sin(2*math.Pi*440*float64(i)/8000))
		batchValues[800+i] = float32(0.5 * math.Sin(2*math.Pi*220*float64(i)/8000))
	}
	wave, err := tensor.From(batchValues, int64(2), int64(800))
	if err != nil {
		t.Fatal(err)
	}
	defer wave.Close()
	mel, err := audio.MelSpectrogram(wave, 8000, audio.MelOptions{FrameSize: 256, HopSize: 128, NumMels: 8, Window: "hann"})
	if err != nil {
		t.Fatalf("MelSpectrogram: %v", err)
	}
	defer mel.Close()

	audioEnc, err := audio.NewAudioEncoder("audio", audio.AudioEncoderConfig{
		NumMels: 8, MaxFrames: 16, HiddenDim: 16, Layers: 1,
		QueryHeads: 2, IntermediateDim: 32, DType: dtype.Float32, RNG: nn.NewRNG(2),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer audioEnc.Close()
	textEnc := tinyTextEncoder(t)
	defer textEnc.Close()
	audioProj, err := NewModalityProjector("audio_proj", ModalityProjectorConfig{InDim: 16, OutDim: 12, Modality: ModalityAudio, DType: dtype.Float32, RNG: nn.NewRNG(4)})
	if err != nil {
		t.Fatal(err)
	}
	defer audioProj.Close()
	textProj, err := NewModalityProjector("text_proj", ModalityProjectorConfig{InDim: 16, OutDim: 12, Modality: ModalityText, DType: dtype.Float32, RNG: nn.NewRNG(5)})
	if err != nil {
		t.Fatal(err)
	}
	defer textProj.Close()
	scorer := &TextAudioScorer{Audio: audioEnc, Text: textEnc, AudioProj: audioProj, TextProj: textProj}

	tape, err := nn.NewTape()
	if err != nil {
		t.Fatal(err)
	}
	defer tape.Close()
	ctx, err := nn.NewContext(tape)
	if err != nil {
		t.Fatal(err)
	}
	tokenTensor, err := tensor.From([]int64{1, 2, 3}, int64(1), int64(3))
	if err != nil {
		t.Fatal(err)
	}
	defer tokenTensor.Close()
	scores, err := scorer.Score(ctx, tapeVar(t, tape, mel), tapeVar(t, tape, tokenTensor))
	if err != nil {
		t.Fatalf("TextAudio Score: %v", err)
	}
	if len(scores) != 1 || len(scores[0]) != 2 {
		t.Fatalf("scores shape = %d x %d, want 1x2", len(scores), len(scores[0]))
	}
	for _, s := range scores[0] {
		if math.IsNaN(s) || math.IsInf(s, 0) || s < -1 || s > 1 {
			t.Fatalf("non-finite or out-of-range cosine: %v", s)
		}
	}
}

func TestVideoTextScorerEndToEnd(t *testing.T) {
	// Frame HWC untuk sampling, lalu salinan CHW untuk scorer vision.
	hwcValues := make([]float32, 3*16*16*3)
	for i := range hwcValues {
		hwcValues[i] = float32(i%13) * 0.01
	}
	hwc, err := tensor.From(hwcValues, int64(3), int64(16), int64(16), int64(3))
	if err != nil {
		t.Fatal(err)
	}
	defer hwc.Close()
	sampled, stamps, err := SampleVideoFrames(hwc, VideoInfo{FPS: 30, FrameCount: 3, Width: 16, Height: 16}, 30, 10)
	if err != nil {
		t.Fatalf("SampleVideoFrames: %v", err)
	}
	defer sampled.Close()
	if len(stamps) != 3 {
		t.Fatalf("timestamps = %v, want 3 frame stamps", stamps)
	}
	sampledValues, err := tensor.Read[float32](sampled)
	if err != nil {
		t.Fatal(err)
	}
	// Susun batch CHW [3,3,16,16] dari frame HWC tersampling.
	chwValues := make([]float32, len(sampledValues))
	for frame := 0; frame < 3; frame++ {
		for y := 0; y < 16; y++ {
			for x := 0; x < 16; x++ {
				for c := 0; c < 3; c++ {
					srcIdx := (frame*16+y)*16*3 + x*3 + c
					dstIdx := (frame*3+c)*16*16 + y*16 + x
					chwValues[dstIdx] = sampledValues[srcIdx]
				}
			}
		}
	}
	frameTensor, err := tensor.From(chwValues, int64(3), int64(3), int64(16), int64(16))
	if err != nil {
		t.Fatal(err)
	}
	defer frameTensor.Close()

	visionEnc, err := vision.NewVisionEncoder("vision", vision.VisionEncoderConfig{
		Height: 16, Width: 16, PatchSize: 4, HiddenDim: 16, Layers: 1,
		QueryHeads: 2, IntermediateDim: 32, DType: dtype.Float32, RNG: nn.NewRNG(3),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer visionEnc.Close()
	textEnc := tinyTextEncoder(t)
	defer textEnc.Close()
	videoProj, err := NewModalityProjector("video_proj", ModalityProjectorConfig{InDim: 16, OutDim: 12, Modality: ModalityVideo, DType: dtype.Float32, RNG: nn.NewRNG(4)})
	if err != nil {
		t.Fatal(err)
	}
	defer videoProj.Close()
	textProj, err := NewModalityProjector("text_proj", ModalityProjectorConfig{InDim: 16, OutDim: 12, Modality: ModalityText, DType: dtype.Float32, RNG: nn.NewRNG(5)})
	if err != nil {
		t.Fatal(err)
	}
	defer textProj.Close()
	scorer := &VideoTextScorer{Vision: visionEnc, Text: textEnc, VideoProj: videoProj, TextProj: textProj}

	run := func() float64 {
		tape, err := nn.NewTape()
		if err != nil {
			t.Fatal(err)
		}
		defer tape.Close()
		ctx, err := nn.NewContext(tape)
		if err != nil {
			t.Fatal(err)
		}
		tokenTensor, err := tensor.From([]int64{2, 5, 9, 1}, int64(1), int64(4))
		if err != nil {
			t.Fatal(err)
		}
		defer tokenTensor.Close()
		score, err := scorer.Score(ctx, tapeVar(t, tape, frameTensor), tapeVar(t, tape, tokenTensor))
		if err != nil {
			t.Fatalf("VideoText Score: %v", err)
		}
		return score
	}
	first := run()
	second := run()
	if first != second {
		t.Fatalf("video-text score must be deterministic: %v vs %v", first, second)
	}
	if math.IsNaN(first) || math.IsInf(first, 0) || first < -1 || first > 1 {
		t.Fatalf("score out of range: %v", first)
	}
}
