package transformer

import (
	"context"
	"math"
	"math/rand"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/storage"
)

// skeletonAllocator adalah storage.Allocator yang selalu mengembalikan
// lazy storage nol tanpa mengalokasikan byte backing (materialisasi
// hanya terjadi bila benar-benar dibaca).
type skeletonAllocator struct{}

func (skeletonAllocator) Allocate(_ context.Context, size int64) (storage.Storage, error) {
	return storage.NewLazyStorage(size, func() ([]byte, error) { return make([]byte, size), nil })
}

// skeletonStorageFor mengembalikan storage skeleton untuk bobot
// berbentuk dims bila enabled, selain itu nil (jalur alokasi normal).
func skeletonStorageFor(enabled bool, elementType dtype.DType, dims ...int64) (storage.Storage, error) {
	if !enabled {
		return nil, nil
	}
	elemSize, err := elementType.Size()
	if err != nil {
		return nil, err
	}
	numel := int64(1)
	for _, d := range dims {
		if d <= 0 {
			return nil, errs.ErrInvalidShape
		}
		if numel > math.MaxInt64/d {
			return nil, errs.ErrShapeOverflow
		}
		numel *= d
	}
	if elemSize > 0 && numel > math.MaxInt64/elemSize {
		return nil, errs.ErrShapeOverflow
	}
	return storage.NewLazyStorage(numel*elemSize, func() ([]byte, error) { return make([]byte, numel*elemSize), nil })
}

// attentionConfigFor membangun AttentionConfig dari konfigurasi ter-resolve.
// Position learned ditangani di embedding, bukan di attention, sehingga
// attention hanya menerima "rope" atau "none".
func (r resolvedModelConfig) attentionConfig(causal bool, rng *rand.Rand) AttentionConfig {
	position := ComponentPositionNone
	if r.Position == ComponentPositionRoPE {
		position = ComponentPositionRoPE
	}
	return AttentionConfig{
		ModelDim:      r.HiddenDim,
		QueryHeads:    r.QueryHeads,
		KeyValueHeads: r.KVHeads,
		HeadDim:       r.ResolvedHeadDim,
		Causal:        causal,
		DType:         r.ElementType,
		RNG:           rng,
		Bias:          r.AttnBias,
		Skeleton:      r.SkeletonWeights,
		Position:      position,
		RoPETheta:     r.RoPETheta,
		MaxSeqLen:     r.MaxSeqLen,
	}
}

// blockConfigFor membangun BlockConfig dari konfigurasi ter-resolve.
func (r resolvedModelConfig) blockConfig(causal bool, rng *rand.Rand) BlockConfig {
	return BlockConfig{
		Attention:   r.attentionConfig(causal, rng),
		HiddenDim:   r.Intermediate,
		Norm:        r.Norm,
		FeedForward: r.FeedForward,
		NormEpsilon: r.NormEpsilon,
	}
}

func modelRNG(cfg ModelConfig) *rand.Rand {
	if cfg.RNG != nil {
		return cfg.RNG
	}
	return nn.NewRNG(1)
}

// CausalDecoderBlock adalah blok decoder-only: causal self-attention,
// residual, norm, feed-forward, residual, norm akhir — pola yang sama
// dengan EncoderBlock agar kedua stack konsisten.
type CausalDecoderBlock struct {
	*nn.ModuleBase
	Attention         *MultiHeadAttention
	Norm1             Norm
	Norm2             Norm
	FeedForward       func(*nn.Context, *autograd.Variable) (*autograd.Variable, error)
	FeedForwardModule nn.Module
}

// NewCausalDecoderBlock membuat blok dekoder kausal. Attention selalu
// causal; RoPE diterapkan internal oleh MultiHeadAttention bila
// config.Position == "rope".
func NewCausalDecoderBlock(name string, config BlockConfig) (*CausalDecoderBlock, error) {
	base, err := nn.NewModule(name)
	if err != nil {
		return nil, err
	}
	attentionConfig := config.Attention
	attentionConfig.Causal = true
	// Registrasi segera per anak (lihat NewEncoderBlock).
	attention, err := NewMultiHeadAttention("attention", attentionConfig)
	if err != nil {
		_ = base.Close()
		return nil, err
	}
	if err := base.RegisterModule(attention); err != nil {
		_ = attention.Close()
		_ = base.Close()
		return nil, err
	}
	norm1, err := newNorm("norm1", config.Norm, config.Attention.ModelDim, config.Attention.DType, config.NormEpsilon)
	if err != nil {
		_ = base.Close()
		return nil, err
	}
	if err := base.RegisterModule(norm1); err != nil {
		_ = norm1.Close()
		_ = base.Close()
		return nil, err
	}
	norm2, err := newNorm("norm2", config.Norm, config.Attention.ModelDim, config.Attention.DType, config.NormEpsilon)
	if err != nil {
		_ = base.Close()
		return nil, err
	}
	if err := base.RegisterModule(norm2); err != nil {
		_ = norm2.Close()
		_ = base.Close()
		return nil, err
	}
	feedForward, forward, err := newFeedForward("feed_forward", config)
	if err != nil {
		_ = base.Close()
		return nil, err
	}
	if err := base.RegisterModule(feedForward); err != nil {
		_ = feedForward.Close()
		_ = base.Close()
		return nil, err
	}
	return &CausalDecoderBlock{
		ModuleBase:        base,
		Attention:         attention,
		Norm1:             norm1,
		Norm2:             norm2,
		FeedForward:       forward,
		FeedForwardModule: feedForward,
	}, nil
}

// Forward menjalankan blok kausal pre-norm pada input
// [batch, time, modelDim]: norm1 -> causal attention -> residual ->
// norm2 -> feed-forward -> residual. Pola ini sama dengan blok
// Llama/Mistral/Qwen2, sehingga bobot checkpoint HF terpetakan langsung
// (input_layernorm adalah norm1, post_attention_layernorm adalah norm2).
// paddingMask memakai konvensi yang sama dengan MultiHeadAttention.
func (b *CausalDecoderBlock) Forward(ctx *nn.Context, input *autograd.Variable, paddingMask []int64) (*autograd.Variable, error) {
	out, _, err := b.forwardWithKV(ctx, input, paddingMask, nil, 0)
	return out, err
}

// forwardWithKV adalah implementasi bersama Forward (prev nil) dan jalur
// inkremental model. Bila prev tidak nil, entri next yang dikembalikan
// dimiliki pemanggil dan hanya terisi pada sukses; pada error next nil.
func (b *CausalDecoderBlock) forwardWithKV(ctx *nn.Context, input *autograd.Variable, paddingMask []int64, prev *LayerKVState, startPos int64) (*autograd.Variable, *LayerKVState, error) {
	if b == nil || ctx == nil || ctx.Tape == nil {
		return nil, nil, errs.ErrInvalidArgument
	}
	normalized, err := b.Norm1.Forward(ctx, input)
	if err != nil {
		return nil, nil, err
	}
	var attention *autograd.Variable
	var next *LayerKVState
	if prev != nil {
		attention, next, err = b.Attention.ForwardWithKV(ctx, normalized, prev)
	} else {
		attention, err = b.Attention.Forward(ctx, normalized, normalized, normalized, paddingMask)
	}
	if err != nil {
		return nil, nil, err
	}
	fail := func(err error) (*autograd.Variable, *LayerKVState, error) {
		if next != nil {
			_ = next.close()
		}
		return nil, nil, err
	}
	residual, err := ctx.Tape.Add(input, attention)
	if err != nil {
		return fail(err)
	}
	normalized, err = b.Norm2.Forward(ctx, residual)
	if err != nil {
		return fail(err)
	}
	projected, err := b.FeedForward(ctx, normalized)
	if err != nil {
		return fail(err)
	}
	out, err := ctx.Tape.Add(residual, projected)
	if err != nil {
		return fail(err)
	}
	return out, next, nil
}

// buildPositionEmbedding membuat embedding posisional terpelajar bila
// skema posisi resolved adalah learned; selain itu nil.
func buildPositionEmbedding(name string, r resolvedModelConfig, rng *rand.Rand) (*LearnedPositionEmbedding, error) {
	if r.Position != ComponentPositionLearned {
		return nil, nil
	}
	return NewLearnedPositionEmbedding(name, r.MaxSeqLen, r.HiddenDim, r.ElementType, rng)
}

// applyPosition menambahkan posisi terpelajar bila ada.
func applyPosition(ctx *nn.Context, pos *LearnedPositionEmbedding, input *autograd.Variable) (*autograd.Variable, error) {
	if pos == nil {
		return input, nil
	}
	return pos.Forward(ctx, input)
}
