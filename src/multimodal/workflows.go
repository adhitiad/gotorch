package multimodal

import (
	"fmt"
	"math"
	"time"

	"github.com/adhitiad/gotorch/src/audio"
	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
	"github.com/adhitiad/gotorch/src/vision"
)

// maxScoreElements membatasi jumlah elemen matriks skor cosinus yang
// dialokasikan sekaligus (numTexts × numImages).
const maxScoreElements = 1 << 24

func readVariableValues(variable *autograd.Variable) ([]float64, []int64, error) {
	value, err := variable.Value()
	if err != nil {
		return nil, nil, err
	}
	defer value.Close()
	meta, err := value.Metadata()
	if err != nil {
		return nil, nil, err
	}
	dims := append([]int64(nil), meta.Shape().Dims()...)
	switch meta.DType() {
	case dtype.Float32:
		items, err := tensor.Read[float32](value)
		if err != nil {
			return nil, nil, err
		}
		out := make([]float64, len(items))
		for i, v := range items {
			out[i] = float64(v)
		}
		return out, dims, nil
	case dtype.Float64:
		items, err := tensor.Read[float64](value)
		return items, dims, err
	default:
		return nil, nil, fmt.Errorf("%w: dtype %s (float32/float64 only)", errs.ErrUnsupportedDType, meta.DType())
	}
}

func cosineWithZeroCheck(a, b []float64) (float64, error) {
	if len(a) != len(b) || len(a) == 0 {
		return 0, fmt.Errorf("%w: embedding lengths %d and %d", errs.ErrInvalidArgument, len(a), len(b))
	}
	// Komponen wajib finite. Skala per vektor dengan komponen maksimum
	// mencegah kuadrat Inf/NaN dari nilai sah berukuran ~1e200 yang
	// sebelumnya lolos sebagai skor NaN.
	maxA, maxB := 0.0, 0.0
	for i := range a {
		if math.IsNaN(a[i]) || math.IsInf(a[i], 0) || math.IsNaN(b[i]) || math.IsInf(b[i], 0) {
			return 0, fmt.Errorf("%w: embedding component %d is not finite", errs.ErrInvalidArgument, i)
		}
		if v := math.Abs(a[i]); v > maxA {
			maxA = v
		}
		if v := math.Abs(b[i]); v > maxB {
			maxB = v
		}
	}
	if maxA == 0 || maxB == 0 {
		return 0, fmt.Errorf("%w: zero embedding cannot be scored", errs.ErrInvalidArgument)
	}
	var dot, na, nb float64
	for i := range a {
		ai := a[i] / maxA
		bi := b[i] / maxB
		dot += ai * bi
		na += ai * ai
		nb += bi * bi
	}
	if na == 0 || nb == 0 {
		return 0, fmt.Errorf("%w: zero embedding cannot be scored", errs.ErrInvalidArgument)
	}
	score := dot / (math.Sqrt(na) * math.Sqrt(nb))
	if math.IsNaN(score) || math.IsInf(score, 0) {
		return 0, fmt.Errorf("%w: cosine score is not finite", errs.ErrInvalidArgument)
	}
	return score, nil
}

func projectPooled(ctx *nn.Context, pooled *autograd.Variable, projector *ModalityProjector) (*autograd.Variable, error) {
	return projector.Forward(ctx, pooled)
}

func textPooled(ctx *nn.Context, encoder *transformer.EncoderModel, tokens *autograd.Variable) (*autograd.Variable, error) {
	encoded, err := encoder.Forward(ctx, tokens, nil)
	if err != nil {
		return nil, err
	}
	return transformer.MeanPoolTime(ctx, encoded)
}

// TextImageScorer menilai kemiripan teks terhadap citra melalui encoder
// vision dan encoder teks yang diproyeksikan ke ruang bersama.
type TextImageScorer struct {
	Images    *vision.VisionEncoder
	Text      *transformer.EncoderModel
	ImageProj *ModalityProjector
	TextProj  *ModalityProjector
}

// Score menghitung matriks skor cosinus [numTexts][numImages] antara teks
// token [numTexts, seq] int64 dan citra [numImages, C, H, W]. Kedua
// variabel harus dibuat pada tape yang sama dengan ctx.
func (s *TextImageScorer) Score(ctx *nn.Context, images, tokens *autograd.Variable) ([][]float64, error) {
	if s == nil || s.Images == nil || s.Text == nil || s.ImageProj == nil || s.TextProj == nil {
		return nil, fmt.Errorf("%w: text-image scorer is not fully configured", errs.ErrInvalidArgument)
	}
	imagePooled, err := s.Images.Forward(ctx, images)
	if err != nil {
		return nil, err
	}
	imageProjected, err := projectPooled(ctx, imagePooled, s.ImageProj)
	if err != nil {
		return nil, err
	}
	textPooledVar, err := textPooled(ctx, s.Text, tokens)
	if err != nil {
		return nil, err
	}
	textProjected, err := projectPooled(ctx, textPooledVar, s.TextProj)
	if err != nil {
		return nil, err
	}
	imageValues, imageDims, err := readVariableValues(imageProjected)
	if err != nil {
		return nil, err
	}
	textValues, textDims, err := readVariableValues(textProjected)
	if err != nil {
		return nil, err
	}
	if len(imageDims) != 2 || len(textDims) != 2 || imageDims[1] != textDims[1] {
		return nil, fmt.Errorf("%w: projected dims %v and %v must share the embedding dim", errs.ErrInvalidShape, imageDims, textDims)
	}
	return cosineMatrix(textValues, textDims[0], textDims[1], imageValues, imageDims[0])
}

func cosineMatrix(textValues []float64, numText, dim int64, imageValues []float64, numImages int64) ([][]float64, error) {
	// Matriks skor mengalokasikan numText*numImages float64; produk yang
	// tak terbatas akan panic/OOM dari masukan tensor kecil yang sah.
	if numText < 0 || numImages < 0 || dim < 0 {
		return nil, fmt.Errorf("%w: negative score matrix dims %d/%d/%d", errs.ErrInvalidArgument, numText, numImages, dim)
	}
	if numText > 0 && numImages > int64(1<<62)/numText {
		return nil, fmt.Errorf("%w: score matrix %d x %d overflows", errs.ErrInvalidArgument, numText, numImages)
	}
	if elems := numText * numImages; elems > maxScoreElements {
		return nil, fmt.Errorf("%w: score matrix %d x %d exceeds %d elements", errs.ErrInvalidArgument, numText, numImages, maxScoreElements)
	}
	scores := make([][]float64, numText)
	for i := int64(0); i < numText; i++ {
		scores[i] = make([]float64, numImages)
		for j := int64(0); j < numImages; j++ {
			score, err := cosineWithZeroCheck(textValues[i*dim:(i+1)*dim], imageValues[j*dim:(j+1)*dim])
			if err != nil {
				return nil, err
			}
			scores[i][j] = score
		}
	}
	return scores, nil
}

// TextAudioScorer menilai kemiripan teks terhadap audio melalui encoder
// audio (atas fitur mel) dan encoder teks.
type TextAudioScorer struct {
	Audio     *audio.AudioEncoder
	Text      *transformer.EncoderModel
	AudioProj *ModalityProjector
	TextProj  *ModalityProjector
}

// Score menghitung matriks skor cosinus [numTexts][numAudios] antara teks
// token [numTexts, seq] dan fitur audio [numAudios, frames, mels].
func (s *TextAudioScorer) Score(ctx *nn.Context, audios, tokens *autograd.Variable) ([][]float64, error) {
	if s == nil || s.Audio == nil || s.Text == nil || s.AudioProj == nil || s.TextProj == nil {
		return nil, fmt.Errorf("%w: text-audio scorer is not fully configured", errs.ErrInvalidArgument)
	}
	audioPooled, err := s.Audio.Forward(ctx, audios)
	if err != nil {
		return nil, err
	}
	audioProjected, err := projectPooled(ctx, audioPooled, s.AudioProj)
	if err != nil {
		return nil, err
	}
	textPooledVar, err := textPooled(ctx, s.Text, tokens)
	if err != nil {
		return nil, err
	}
	textProjected, err := projectPooled(ctx, textPooledVar, s.TextProj)
	if err != nil {
		return nil, err
	}
	audioValues, audioDims, err := readVariableValues(audioProjected)
	if err != nil {
		return nil, err
	}
	textValues, textDims, err := readVariableValues(textProjected)
	if err != nil {
		return nil, err
	}
	if len(audioDims) != 2 || len(textDims) != 2 || audioDims[1] != textDims[1] {
		return nil, fmt.Errorf("%w: projected dims %v and %v must share the embedding dim", errs.ErrInvalidShape, audioDims, textDims)
	}
	return cosineMatrix(textValues, textDims[0], textDims[1], audioValues, audioDims[0])
}

// SampleVideoFrames memilih frame dari tensor video [frames, H, W, C]
// dengan langkah sesuai rasio fps sumber ke fps target, dan menghasilkan
// timestamp per frame terpilih. Batas maxFrames (>0) menolak hasil yang
// akan melebihinya secara eksplisit. Tensor hasil memiliki dtype dan
// layout yang sama dengan masukan; pemanggil memiliki hasilnya.
func SampleVideoFrames(frames *tensor.Tensor, info VideoInfo, targetFPS float64, maxFrames int) (*tensor.Tensor, []Timestamp, error) {
	if frames == nil {
		return nil, nil, fmt.Errorf("%w: nil video frames tensor", errs.ErrInvalidArgument)
	}
	if math.IsNaN(info.FPS) || math.IsInf(info.FPS, 0) || info.FPS <= 0 {
		return nil, nil, fmt.Errorf("%w: video FPS must be positive and finite, got %v", errs.ErrInvalidArgument, info.FPS)
	}
	if math.IsNaN(targetFPS) || math.IsInf(targetFPS, 0) || targetFPS < 0 {
		return nil, nil, fmt.Errorf("%w: target FPS must be positive and finite, got %v", errs.ErrInvalidArgument, targetFPS)
	}
	meta, err := frames.Metadata()
	if err != nil {
		return nil, nil, err
	}
	dims := meta.Shape().Dims()
	if len(dims) != 4 {
		return nil, nil, fmt.Errorf("%w: video frames rank %d, want 4 [frames, H, W, C]", errs.ErrInvalidShape, len(dims))
	}
	totalFrames := dims[0]
	if info.FrameCount > 0 && info.FrameCount != totalFrames {
		return nil, nil, fmt.Errorf("%w: video info frame count %d differs from tensor frames %d", errs.ErrInvalidArgument, info.FrameCount, totalFrames)
	}
	if targetFPS <= 0 {
		targetFPS = info.FPS
	}
	stride := int64(math.Round(info.FPS / targetFPS))
	if stride < 1 {
		stride = 1
	}
	var indices []int64
	for i := int64(0); i < totalFrames; i += stride {
		indices = append(indices, i)
	}
	if maxFrames > 0 && len(indices) > maxFrames {
		return nil, nil, fmt.Errorf("%w: sampled frames %d exceed max %d (lower target FPS or raise bound)", errs.ErrInvalidArgument, len(indices), maxFrames)
	}
	if len(indices) == 0 {
		return nil, nil, fmt.Errorf("%w: video has no frames to sample", errs.ErrInvalidShape)
	}
	values, err := readFlatFloatsLocal(frames)
	if err != nil {
		return nil, nil, err
	}
	perFrame := dims[1] * dims[2] * dims[3]
	out := make([]float64, 0, int64(len(indices))*perFrame)
	timestamps := make([]Timestamp, 0, len(indices))
	frameDuration := time.Duration(float64(time.Second) / info.FPS)
	for _, idx := range indices {
		out = append(out, values[idx*perFrame:(idx+1)*perFrame]...)
		start := time.Duration(float64(idx) / info.FPS * float64(time.Second))
		timestamps = append(timestamps, Timestamp{Start: start, End: start + frameDuration})
	}
	outDims := []int64{int64(len(indices)), dims[1], dims[2], dims[3]}
	result, err := writeFlatFloatsLocal(meta.DType(), outDims, out)
	if err != nil {
		return nil, nil, err
	}
	return result, timestamps, nil
}

func readFlatFloatsLocal(t *tensor.Tensor) ([]float64, error) {
	meta, err := t.Metadata()
	if err != nil {
		return nil, err
	}
	switch meta.DType() {
	case dtype.Float32:
		values, err := tensor.Read[float32](t)
		if err != nil {
			return nil, err
		}
		out := make([]float64, len(values))
		for i, v := range values {
			out[i] = float64(v)
		}
		return out, nil
	case dtype.Float64:
		return tensor.Read[float64](t)
	default:
		return nil, fmt.Errorf("%w: dtype %s (float32/float64 only)", errs.ErrUnsupportedDType, meta.DType())
	}
}

func writeFlatFloatsLocal(elementType dtype.DType, dims []int64, values []float64) (*tensor.Tensor, error) {
	out, err := tensor.NewTensor(elementType, dims...)
	if err != nil {
		return nil, err
	}
	if elementType == dtype.Float32 {
		converted := make([]float32, len(values))
		for i, v := range values {
			converted[i] = float32(v)
		}
		err = tensor.Write(out, converted)
	} else {
		err = tensor.Write(out, values)
	}
	if err != nil {
		_ = out.Close()
		return nil, err
	}
	return out, nil
}

// VideoTextScorer menilai kemiripan teks terhadap video yang sudah
// terekstrak menjadi tensor frame [frames, C, H, W] (batch vision per
// frame), dengan pooling rata-rata atas waktu setelah encoder vision.
type VideoTextScorer struct {
	Vision    *vision.VisionEncoder
	Text      *transformer.EncoderModel
	VideoProj *ModalityProjector
	TextProj  *ModalityProjector
}

// Score menghitung skor cosinus tunggal antara teks [1, seq] dan video
// [frames, C, H, W].
func (s *VideoTextScorer) Score(ctx *nn.Context, frames, tokens *autograd.Variable) (float64, error) {
	if s == nil || s.Vision == nil || s.Text == nil || s.VideoProj == nil || s.TextProj == nil {
		return 0, fmt.Errorf("%w: video-text scorer is not fully configured", errs.ErrInvalidArgument)
	}
	pooledFrames, err := s.Vision.Forward(ctx, frames)
	if err != nil {
		return 0, err
	}
	// pooledFrames: [frames, hidden] -> [1, frames, hidden] -> mean pool.
	pooledDims, _, err := readVariableValues(pooledFrames)
	if err != nil {
		return 0, err
	}
	_ = pooledDims
	videoSeq, err := nn.Reshape(ctx, pooledFrames, int64(1), pooledFramesDim(pooledFrames), s.VisionHiddenDim())
	if err != nil {
		return 0, err
	}
	videoPooled, err := transformer.MeanPoolTime(ctx, videoSeq)
	if err != nil {
		return 0, err
	}
	videoProjected, err := projectPooled(ctx, videoPooled, s.VideoProj)
	if err != nil {
		return 0, err
	}
	textPooledVar, err := textPooled(ctx, s.Text, tokens)
	if err != nil {
		return 0, err
	}
	textProjected, err := projectPooled(ctx, textPooledVar, s.TextProj)
	if err != nil {
		return 0, err
	}
	videoValues, _, err := readVariableValues(videoProjected)
	if err != nil {
		return 0, err
	}
	textValues, _, err := readVariableValues(textProjected)
	if err != nil {
		return 0, err
	}
	return cosineWithZeroCheck(textValues, videoValues)
}

func pooledFramesDim(v *autograd.Variable) int64 {
	value, err := v.Value()
	if err != nil {
		return 0
	}
	defer value.Close()
	meta, err := value.Metadata()
	if err != nil {
		return 0
	}
	dims := meta.Shape().Dims()
	if len(dims) != 2 {
		return 0
	}
	return dims[0]
}

// VisionHiddenDim mengembalikan dimensi pooled encoder vision scorer.
func (s *VideoTextScorer) VisionHiddenDim() int64 {
	if s == nil || s.Vision == nil {
		return 0
	}
	return s.Vision.Config().HiddenDim
}
