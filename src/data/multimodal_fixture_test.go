package data

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestPairSampleMultimodal(t *testing.T) {
	base := sampleWithFields(t, map[string]any{"text": "halo"})
	withID, err := WithSampleID(base, "ex1")
	if err != nil {
		t.Fatalf("WithSampleID: %v", err)
	}
	imageSample, err := PreprocessImage(context.Background(), makeTestImage(), ImagePreprocessOptions{})
	if err != nil {
		t.Fatalf("PreprocessImage: %v", err)
	}
	paired, err := PairSample(withID, imageSample, ModalityImage)
	if err != nil {
		t.Fatalf("PairSample: %v", err)
	}
	if modality, _ := paired.Value("modality"); modality != "image" {
		t.Fatalf("modality = %v, want image", modality)
	}
	if _, ok := paired.Value("image_pixels"); !ok {
		t.Fatalf("field image_pixels hilang: %v", paired.Names())
	}
	if _, ok := paired.Value("image_width"); !ok {
		t.Fatalf("field image_width (sudah berprefix) harus dipertahankan: %v", paired.Names())
	}
	if id, ok := SampleID(paired); !ok || id != "ex1" {
		t.Fatalf("sample_id setelah pairing = %q, %v", id, ok)
	}

	otherImage, err := WithSampleID(imageSample, "ex2")
	if err != nil {
		t.Fatalf("WithSampleID media: %v", err)
	}
	if _, err := PairSample(withID, otherImage, ModalityImage); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("pairing sample_id berbeda = %v, want ErrInvalidArgument", err)
	}
	if _, err := PairSample(withID, imageSample, ModalityText); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("pairing modality text = %v, want ErrInvalidArgument", err)
	}
	if _, err := PairSample(withID, imageSample, Modality("hologram")); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("pairing modality tak dikenal = %v, want ErrInvalidArgument", err)
	}
}

func TestMultimodalFixtureDatasetEndToEnd(t *testing.T) {
	ctx := context.Background()
	root := "testdata/multimodal"
	store, err := NewLocalObjectStore(root)
	if err != nil {
		t.Fatalf("NewLocalObjectStore: %v", err)
	}
	manifest, err := NewJSONLSourceFromObject(ctx, store, "manifest.jsonl")
	if err != nil {
		t.Fatalf("NewJSONLSourceFromObject: %v", err)
	}
	defer manifest.Close()

	tokenizer := NewByteTokenizer()
	if err := ValidateTokenizer(tokenizer, TokenizerRequirements{
		VocabSize:        tokenizer.VocabSize(),
		RequiredSpecials: []string{"[BOS]", "[EOS]", "[PAD]"},
	}); err != nil {
		t.Fatalf("ValidateTokenizer fixture: %v", err)
	}

	var pairedSamples []Sample
	for row := 0; row < 2; row++ {
		record, err := manifest.Next(ctx)
		if err != nil {
			t.Fatalf("manifest Next %d: %v", row, err)
		}
		textValue, _ := record.Value("text")
		text, _ := textValue.(string)
		tokenized, err := TokenizeText(ctx, tokenizer, text)
		if err != nil {
			t.Fatalf("TokenizeText baris %d: %v", row, err)
		}
		textSample, err := tokenized.ToSample()
		if err != nil {
			t.Fatalf("ToSample baris %d: %v", row, err)
		}
		imageName, _ := record.Value("image")
		imageKey, _ := imageName.(string)
		rc, err := store.Open(ctx, imageKey)
		if err != nil {
			t.Fatalf("Open gambar fixture: %v", err)
		}
		imageSample, err := DecodeAndPreprocessImage(ctx, rc, ImageDecodeOptions{}, ImagePreprocessOptions{ToUnitRange: true})
		_ = rc.Close()
		if err != nil {
			t.Fatalf("DecodeAndPreprocessImage fixture: %v", err)
		}
		idValue, _ := record.Value("id")
		rowID, _ := idValue.(string)
		textSample, err = WithSampleID(textSample, rowID)
		if err != nil {
			t.Fatalf("WithSampleID baris %d: %v", row, err)
		}
		paired, err := PairSample(textSample, imageSample, ModalityImage)
		if err != nil {
			t.Fatalf("PairSample baris %d: %v", row, err)
		}
		pairedSamples = append(pairedSamples, paired)
	}

	if len(pairedSamples) != 2 {
		t.Fatalf("paired = %d sampel, want 2", len(pairedSamples))
	}
	if id, ok := SampleID(pairedSamples[0]); !ok || id != "ex1" {
		t.Fatalf("SampleID baris pertama = %q, %v", id, ok)
	}

	// End-to-end batch: collate tensor atas field piksel fixture (4x4x3).
	indices := make([]int64, len(pairedSamples))
	for i := range indices {
		indices[i] = int64(i)
	}
	batch, err := CollateNumericTensors(ctx, pairedSamples, indices, []NumericFieldSpec{
		{Name: "image_pixels", DType: dtype.Float32},
	})
	if err != nil {
		t.Fatalf("CollateNumericTensors fixture: %v", err)
	}
	defer batch.Close()
	raw, ok := batch.Tensor("image_pixels")
	if !ok {
		t.Fatal("tensor image_pixels hilang")
	}
	meta, err := raw.Metadata()
	if err != nil {
		t.Fatalf("Metadata fixture tensor: %v", err)
	}
	dims := meta.Shape().Dims()
	if len(dims) != 2 || dims[0] != 2 || dims[1] != 48 {
		t.Fatalf("dims tensor fixture = %v, want [2 48]", dims)
	}
	values, err := tensor.Read[float32](raw)
	if err != nil {
		t.Fatalf("Read fixture tensor: %v", err)
	}
	if len(values) != 96 {
		t.Fatalf("nilai fixture = %d, want 96 (2 sampel x 4x4x3)", len(values))
	}

	// Audio fixture: decode tone.wav dari object store yang sama.
	audioRC, err := store.Open(ctx, "tone.wav")
	if err != nil {
		t.Fatalf("Open tone.wav: %v", err)
	}
	audio, err := DecodeWAV(audioRC, AudioDecodeOptions{})
	_ = audioRC.Close()
	if err != nil {
		t.Fatalf("DecodeWAV fixture: %v", err)
	}
	if audio.SampleRate != 8000 || audio.Channels != 1 || audio.Frames() != 2000 {
		t.Fatalf("audio fixture = rate %d ch %d frames %d, want 8000/1/2000", audio.SampleRate, audio.Channels, audio.Frames())
	}
	segments, err := SegmentAudio(audio, 800, 800, false)
	if err != nil {
		t.Fatalf("SegmentAudio fixture: %v", err)
	}
	if len(segments) != 2 {
		t.Fatalf("segmen fixture = %d, want 2 (2000 frame / 800)", len(segments))
	}
	features, err := AudioFeatures(segments[0])
	if err != nil {
		t.Fatalf("AudioFeatures fixture: %v", err)
	}
	if peak, _ := features.Value("peak"); peak.(float64) <= 0.4 || peak.(float64) > 0.51 {
		t.Fatalf("peak tone 440Hz amp 0.5 = %v, want ~0.5", peak)
	}
}
