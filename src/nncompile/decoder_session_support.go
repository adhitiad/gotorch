package nncompile

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// decoderArchSpecFromModel menurunkan DecoderArchitectureSpec dari
// konfigurasi ter-resolve model, dengan aturan efektif yang sama
// seperti DecoderModel (KV heads/head dim/theta/tie default).
func decoderArchSpecFromModel(model *transformer.DecoderOnlyModel) (DecoderArchitectureSpec, error) {
	cfg := model.ResolvedConfig()
	kvHeads := cfg.KeyValueHeads
	if kvHeads == 0 {
		kvHeads = cfg.QueryHeads
	}
	headDim := cfg.HeadDim
	if headDim == 0 && cfg.QueryHeads > 0 {
		headDim = cfg.HiddenDim / cfg.QueryHeads
	}
	theta := cfg.RoPETheta
	if theta == 0 {
		theta = 10000
	}
	tie := model.Descriptor().TiedWeights
	if cfg.TieWeights != nil {
		tie = *cfg.TieWeights
	}
	if model.Head != nil && model.Head.Tied() {
		tie = true
	}
	spec := DecoderArchitectureSpec{
		ModelType:       "llama",
		VocabularySize:  cfg.VocabularySize,
		HiddenDim:       cfg.HiddenDim,
		IntermediateDim: cfg.IntermediateDim,
		Layers:          cfg.Layers,
		QueryHeads:      cfg.QueryHeads,
		KVHeads:         kvHeads,
		HeadDim:         headDim,
		MaxSeqLen:       cfg.MaxSeqLen,
		RoPETheta:       theta,
		TieWeights:      tie,
		Norm:            cfg.Norm,
		FeedForward:     cfg.FeedForward,
		Position:        cfg.Position,
	}
	if err := spec.Validate(); err != nil {
		return DecoderArchitectureSpec{}, fmt.Errorf("%w: decoder session architecture from model: %v", errs.ErrUnsupportedOperation, err)
	}
	return spec, nil
}

// ropeSliceLocked membuat tensor cosine/sine untuk baris absolut
// [start, start+length) tabel RoPE block pertama, dalam dtype sesi.
func (s *CompiledDecoderSession) ropeSliceLocked(start, length int64) (*tensor.Tensor, *tensor.Tensor, error) {
	pairs := s.arch.HeadDim / 2
	sliceBuffer := func(buffer *nn.Buffer) ([]float64, error) {
		value := buffer.Value()
		if value == nil {
			return nil, errs.ErrInvalidState
		}
		meta, err := value.Metadata()
		if err != nil {
			return nil, err
		}
		dims := meta.Shape().Dims()
		if len(dims) != 2 || dims[0] != s.rotary.MaxLength || dims[1] != pairs {
			return nil, fmt.Errorf("%w: RoPE buffer shape %v, want [%d %d]", errs.ErrInvalidState, dims, s.rotary.MaxLength, pairs)
		}
		if start < 0 || start+length > s.rotary.MaxLength {
			return nil, fmt.Errorf("%w: RoPE slice [%d,%d) outside table length %d", errs.ErrResourceExhausted, start, start+length, s.rotary.MaxLength)
		}
		var values []float64
		switch meta.DType() {
		case dtype.Float64:
			values, err = tensor.Read[float64](value)
		case dtype.Float32:
			items, readErr := tensor.Read[float32](value)
			if readErr != nil {
				return nil, readErr
			}
			values = make([]float64, len(items))
			for i, item := range items {
				values[i] = float64(item)
			}
			err = nil
		default:
			return nil, fmt.Errorf("%w: RoPE buffer dtype %s", errs.ErrUnsupportedDType, meta.DType())
		}
		if err != nil {
			return nil, err
		}
		offset := int(start * pairs)
		count := int(length * pairs)
		if offset+count > len(values) {
			return nil, errs.ErrInvalidState
		}
		out := make([]float64, count)
		copy(out, values[offset:offset+count])
		return out, nil
	}
	cosValues, err := sliceBuffer(s.rotary.Cosine)
	if err != nil {
		return nil, nil, err
	}
	sinValues, err := sliceBuffer(s.rotary.Sine)
	if err != nil {
		return nil, nil, err
	}
	makeTensor := func(values []float64) (*tensor.Tensor, error) {
		if s.dtype == dtype.Float32 {
			items := make([]float32, len(values))
			for i, v := range values {
				items[i] = float32(v)
			}
			return tensor.From(items, length, pairs)
		}
		return tensor.From(values, length, pairs)
	}
	cosTensor, err := makeTensor(cosValues)
	if err != nil {
		return nil, nil, err
	}
	sinTensor, err := makeTensor(sinValues)
	if err != nil {
		_ = cosTensor.Close()
		return nil, nil, err
	}
	return cosTensor, sinTensor, nil
}

// closeKVOutputs menutup tensor output KV milik satu langkah yang
// gagal dikomit; logits yang diteruskan sebagai keep tidak disentuh
// (pemanggil menutupnya sendiri pada jalur error tersebut).
func closeKVOutputs(entry *decoderStepGraph, outs map[compiler.ValueID]*tensor.Tensor, keep *tensor.Tensor) {
	closed := make(map[*tensor.Tensor]bool)
	closeOne := func(t *tensor.Tensor) {
		if t == nil || t == keep || closed[t] {
			return
		}
		closed[t] = true
		_ = t.Close()
	}
	for _, id := range entry.kvKeyOuts {
		closeOne(outs[id])
	}
	for _, id := range entry.kvValueOuts {
		closeOne(outs[id])
	}
}
