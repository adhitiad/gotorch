package multimodal

import (
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/vision"
)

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
