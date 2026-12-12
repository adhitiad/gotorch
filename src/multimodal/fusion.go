package multimodal

import (
	"fmt"
	"hash/fnv"
	"math/rand"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// ModalityProjector memproyeksikan fitur satu modalitas ke dimensi ruang
// bersama. Embedding tipe modalitas diwujudkan sebagai bias Linear yang
// diinisialisasi deterministik dari nama modalitas (hash FNV), sehingga
// modalitas yang berbeda dapat dibedakan bahkan sebelum pelatihan;
// bias tetap parameter yang dapat dilatih seperti biasa.
type ModalityProjector struct {
	*nn.ModuleBase
	Linear   *nn.Linear
	Modality string
}

// ModalityProjectorConfig mengonfigurasi proyeksi modalitas.
type ModalityProjectorConfig struct {
	InDim    int64
	OutDim   int64
	Modality string
	DType    dtype.DType
	RNG      *rand.Rand
}

// Validate memeriksa konfigurasi proyektor.
func (c ModalityProjectorConfig) Validate() error {
	if c.InDim <= 0 || c.OutDim <= 0 {
		return fmt.Errorf("%w: projector dims must be positive (%d -> %d)", errs.ErrInvalidShape, c.InDim, c.OutDim)
	}
	if !IsModality(c.Modality) {
		return fmt.Errorf("%w: unknown modality %q", errs.ErrInvalidArgument, c.Modality)
	}
	switch c.DType {
	case dtype.Invalid, dtype.Float32, dtype.Float64:
	default:
		return fmt.Errorf("%w: projector dtype %v (float32/float64 only)", errs.ErrUnsupportedDType, c.DType)
	}
	return nil
}

func modalityBiasInit(modality string, elementType dtype.DType) nn.ParameterInit {
	return func(_ *rand.Rand, value *tensor.Tensor) error {
		meta, err := value.Metadata()
		if err != nil {
			return err
		}
		count, err := meta.Numel()
		if err != nil {
			return err
		}
		h := fnv.New32a()
		_, _ = h.Write([]byte(modality))
		rng := rand.New(rand.NewSource(int64(h.Sum32())))
		values := make([]float64, count)
		for i := range values {
			values[i] = rng.NormFloat64() * 0.1
		}
		if elementType == dtype.Float32 {
			converted := make([]float32, len(values))
			for i, v := range values {
				converted[i] = float32(v)
			}
			return tensor.Write(value, converted)
		}
		return tensor.Write(value, values)
	}
}

// NewModalityProjector membuat proyektor untuk satu modalitas.
func NewModalityProjector(name string, cfg ModalityProjectorConfig) (*ModalityProjector, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	base, err := nn.NewModule(name)
	if err != nil {
		return nil, err
	}
	fail := func(err error) (*ModalityProjector, error) {
		_ = base.Close()
		return nil, err
	}
	rng := cfg.RNG
	if rng == nil {
		rng = nn.NewRNG(1)
	}
	elementType := cfg.DType
	if elementType == dtype.Invalid {
		elementType = dtype.Float64
	}
	linear, err := nn.NewLinear("linear", nn.LinearConfig{
		In: cfg.InDim, Out: cfg.OutDim, DType: elementType, Bias: true, RNG: rng,
		BiasInit: modalityBiasInit(cfg.Modality, elementType),
	})
	if err != nil {
		return fail(err)
	}
	if err := base.RegisterModule(linear); err != nil {
		_ = linear.Close()
		return fail(err)
	}
	return &ModalityProjector{ModuleBase: base, Linear: linear, Modality: cfg.Modality}, nil
}

// InputDim mengembalikan dimensi masukan proyektor.
func (p *ModalityProjector) InputDim() int64 {
	if p == nil || p.Linear == nil {
		return 0
	}
	return p.Linear.InputDim()
}

// OutputDim mengembalikan dimensi ruang bersama.
func (p *ModalityProjector) OutputDim() int64 {
	if p == nil || p.Linear == nil {
		return 0
	}
	return p.Linear.OutputDim()
}

// Forward memproyeksikan input [batch, inDim] (seperti Linear pada nn).
func (p *ModalityProjector) Forward(ctx *nn.Context, input *autograd.Variable) (*autograd.Variable, error) {
	if p == nil || p.ModuleBase == nil || ctx == nil || ctx.Tape == nil {
		return nil, errs.ErrInvalidArgument
	}
	return p.Linear.Forward(ctx, input)
}

// FusionBlockConfig mengonfigurasi satu blok fusi cross-attention.
type FusionBlockConfig struct {
	HiddenDim       int64
	QueryHeads      int64
	KeyValueHeads   int64
	HeadDim         int64
	IntermediateDim int64
	Norm            string // "", "layer", "rms"
	FeedForward     string // "", "gelu", "swiglu"
	DType           dtype.DType
	RNG             *rand.Rand
}

// Validate memeriksa konfigurasi blok fusi melalui validasi ModelConfig.
func (c FusionBlockConfig) Validate() error {
	modelCfg := transformer.ModelConfig{
		VocabularySize: 1, HiddenDim: c.HiddenDim, Layers: 1,
		QueryHeads: c.QueryHeads, KeyValueHeads: c.KeyValueHeads, HeadDim: c.HeadDim,
		IntermediateDim: c.IntermediateDim, MaxSeqLen: 1,
		Norm: c.Norm, FeedForward: c.FeedForward, Position: transformer.ComponentPositionNone,
		DType: c.DType,
	}
	return modelCfg.Validate()
}

func fusionNorm(name, mode string, features int64, elementType dtype.DType) (transformer.Norm, error) {
	switch mode {
	case "", "layer":
		return nn.NewLayerNorm(name, nn.LayerNormConfig{Features: features, DType: elementType})
	case "rms":
		return nn.NewRMSNorm(name, nn.RMSNormConfig{Features: features, DType: elementType})
	default:
		return nil, fmt.Errorf("%w: unsupported fusion norm %q", errs.ErrInvalidArgument, mode)
	}
}

// FusionBlock adalah blok fusi lintas modalitas: self-attention
// non-kausal, cross-attention ke sequence konteks, lalu feed-forward,
// masing-masing dengan residual dan norm (pola residual yang sama
// dengan blok dekoder transformer). Query berasal dari sequence utama,
// key/value dari sequence konteks modalitas lain.
type FusionBlock struct {
	*nn.ModuleBase
	SelfAttention  *transformer.MultiHeadAttention
	CrossAttention *transformer.MultiHeadAttention
	Norm1          transformer.Norm
	Norm2          transformer.Norm
	Norm3          transformer.Norm
	FeedForward    func(*nn.Context, *autograd.Variable) (*autograd.Variable, error)
}

// NewFusionBlock membuat blok fusi dari konfigurasi tervalidasi.
func NewFusionBlock(name string, cfg FusionBlockConfig) (*FusionBlock, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	base, err := nn.NewModule(name)
	if err != nil {
		return nil, err
	}
	fail := func(err error) (*FusionBlock, error) {
		_ = base.Close()
		return nil, err
	}
	rng := cfg.RNG
	if rng == nil {
		rng = nn.NewRNG(1)
	}
	elementType := cfg.DType
	if elementType == dtype.Invalid {
		elementType = dtype.Float64
	}
	attentionCfg := transformer.AttentionConfig{
		ModelDim: cfg.HiddenDim, QueryHeads: cfg.QueryHeads, KeyValueHeads: cfg.KeyValueHeads,
		HeadDim: cfg.HeadDim, Causal: false, DType: elementType, RNG: rng,
	}
	selfAttention, err := transformer.NewMultiHeadAttention("self_attention", attentionCfg)
	if err != nil {
		return fail(err)
	}
	if err := base.RegisterModule(selfAttention); err != nil {
		_ = selfAttention.Close()
		return fail(err)
	}
	crossAttention, err := transformer.NewMultiHeadAttention("cross_attention", attentionCfg)
	if err != nil {
		return fail(err)
	}
	if err := base.RegisterModule(crossAttention); err != nil {
		_ = crossAttention.Close()
		return fail(err)
	}
	norm1, err := fusionNorm("norm1", cfg.Norm, cfg.HiddenDim, elementType)
	if err != nil {
		return fail(err)
	}
	if err := base.RegisterModule(norm1); err != nil {
		_ = norm1.Close()
		return fail(err)
	}
	norm2, err := fusionNorm("norm2", cfg.Norm, cfg.HiddenDim, elementType)
	if err != nil {
		return fail(err)
	}
	if err := base.RegisterModule(norm2); err != nil {
		_ = norm2.Close()
		return fail(err)
	}
	norm3, err := fusionNorm("norm3", cfg.Norm, cfg.HiddenDim, elementType)
	if err != nil {
		return fail(err)
	}
	if err := base.RegisterModule(norm3); err != nil {
		_ = norm3.Close()
		return fail(err)
	}
	intermediate := cfg.IntermediateDim
	if intermediate == 0 {
		intermediate = 4 * cfg.HiddenDim
	}
	ffConfig := transformer.FeedForwardConfig{ModelDim: cfg.HiddenDim, HiddenDim: intermediate, DType: elementType, RNG: rng}
	var ffModule nn.Module
	var ffForward func(*nn.Context, *autograd.Variable) (*autograd.Variable, error)
	switch cfg.FeedForward {
	case "", "gelu":
		ff, ferr := transformer.NewFeedForward("feed_forward", ffConfig)
		if ferr != nil {
			return fail(ferr)
		}
		if err := base.RegisterModule(ff); err != nil {
			_ = ff.Close()
			return fail(err)
		}
		ffModule, ffForward = ff, ff.Forward
	case "swiglu":
		ff, ferr := transformer.NewSwiGLU("feed_forward", ffConfig)
		if ferr != nil {
			return fail(ferr)
		}
		if err := base.RegisterModule(ff); err != nil {
			_ = ff.Close()
			return fail(err)
		}
		ffModule, ffForward = ff, ff.Forward
	default:
		return fail(fmt.Errorf("%w: unsupported fusion feed-forward %q", errs.ErrInvalidArgument, cfg.FeedForward))
	}
	_ = ffModule
	block := &FusionBlock{
		ModuleBase: base, SelfAttention: selfAttention, CrossAttention: crossAttention,
		Norm1: norm1, Norm2: norm2, Norm3: norm3, FeedForward: ffForward,
	}
	return block, nil
}

// Forward menjalankan fusi: x adalah sequence utama [batch, time, dim],
// context adalah sequence modalitas lain yang menjadi key/value
// cross-attention. Mask mengikuti konvensi MultiHeadAttention.
func (b *FusionBlock) Forward(ctx *nn.Context, x, context *autograd.Variable, xPadding, contextPadding []int64) (*autograd.Variable, error) {
	if b == nil || ctx == nil || ctx.Tape == nil {
		return nil, errs.ErrInvalidArgument
	}
	attended, err := b.SelfAttention.Forward(ctx, x, x, x, xPadding)
	if err != nil {
		return nil, err
	}
	residual, err := ctx.Tape.Add(x, attended)
	if err != nil {
		return nil, err
	}
	normalized, err := b.Norm1.Forward(ctx, residual)
	if err != nil {
		return nil, err
	}
	crossed, err := b.CrossAttention.Forward(ctx, normalized, context, context, contextPadding)
	if err != nil {
		return nil, err
	}
	residual, err = ctx.Tape.Add(residual, crossed)
	if err != nil {
		return nil, err
	}
	normalized, err = b.Norm2.Forward(ctx, residual)
	if err != nil {
		return nil, err
	}
	projected, err := b.FeedForward(ctx, normalized)
	if err != nil {
		return nil, err
	}
	residual, err = ctx.Tape.Add(residual, projected)
	if err != nil {
		return nil, err
	}
	return b.Norm3.Forward(ctx, residual)
}
