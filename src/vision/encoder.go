package vision

import (
	"fmt"
	"math/rand"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/transformer"
)

// PatchEmbeddingConfig mengonfigurasi embedding patch berbasis Conv2D.
type PatchEmbeddingConfig struct {
	Height     int64
	Width      int64
	PatchSize  int64
	InChannels int64 // 0 berarti 3
	HiddenDim  int64
	DType      dtype.DType
	RNG        *rand.Rand
}

// Validate memeriksa konfigurasi patch.
func (c PatchEmbeddingConfig) Validate() error {
	if c.Height <= 0 || c.Width <= 0 || c.PatchSize <= 0 || c.HiddenDim <= 0 {
		return fmt.Errorf("%w: patch embedding dims must be positive", errs.ErrInvalidShape)
	}
	if c.Height%c.PatchSize != 0 || c.Width%c.PatchSize != 0 {
		return fmt.Errorf("%w: image %dx%d not divisible by patch size %d", errs.ErrInvalidShape, c.Width, c.Height, c.PatchSize)
	}
	if c.InChannels < 0 {
		return fmt.Errorf("%w: in channels must not be negative", errs.ErrInvalidArgument)
	}
	switch c.DType {
	case dtype.Invalid, dtype.Float32, dtype.Float64:
	default:
		return fmt.Errorf("%w: patch embedding dtype %v (float32/float64 only)", errs.ErrUnsupportedDType, c.DType)
	}
	return nil
}

func (c PatchEmbeddingConfig) resolvedChannels() int64 {
	if c.InChannels == 0 {
		return 3
	}
	return c.InChannels
}

func (c PatchEmbeddingConfig) numPatches() int64 {
	return (c.Height / c.PatchSize) * (c.Width / c.PatchSize)
}

// PatchEmbedding memproyeksikan patch citra menjadi token melalui Conv2D
// berstride sama dengan kernel (patch embedding gaya ViT).
type PatchEmbedding struct {
	*nn.ModuleBase
	Conv      *nn.Conv2D
	PatchSize int64
	GridH     int64
	GridW     int64
	HiddenDim int64
}

// NewPatchEmbedding membuat patch embedding dari konfigurasi.
func NewPatchEmbedding(name string, cfg PatchEmbeddingConfig) (*PatchEmbedding, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	base, err := nn.NewModule(name)
	if err != nil {
		return nil, err
	}
	rng := cfg.RNG
	if rng == nil {
		rng = nn.NewRNG(1)
	}
	conv, err := nn.NewConv2D("conv", nn.Conv2DConfig{
		InChannels: cfg.resolvedChannels(), OutChannels: cfg.HiddenDim,
		KernelH: cfg.PatchSize, KernelW: cfg.PatchSize,
		Stride: cfg.PatchSize, Padding: 0, DType: cfg.DType, Bias: true, RNG: rng,
	})
	if err != nil {
		_ = base.Close()
		return nil, err
	}
	if err := base.RegisterModule(conv); err != nil {
		_ = conv.Close()
		_ = base.Close()
		return nil, err
	}
	return &PatchEmbedding{
		ModuleBase: base, Conv: conv, PatchSize: cfg.PatchSize,
		GridH: cfg.Height / cfg.PatchSize, GridW: cfg.Width / cfg.PatchSize,
		HiddenDim: cfg.HiddenDim,
	}, nil
}

// NumPatches mengembalikan jumlah token patch.
func (p *PatchEmbedding) NumPatches() int64 {
	if p == nil {
		return 0
	}
	return p.GridH * p.GridW
}

// Forward menjalankan patch embedding pada input [batch, C, H, W] dan
// menghasilkan token [batch, numPatches, hidden].
func (p *PatchEmbedding) Forward(ctx *nn.Context, input *autograd.Variable) (*autograd.Variable, error) {
	if p == nil || p.ModuleBase == nil || ctx == nil || ctx.Tape == nil {
		return nil, errs.ErrInvalidArgument
	}
	if input == nil {
		return nil, errs.ErrInvalidArgument
	}
	value, err := input.Value()
	if err != nil {
		return nil, err
	}
	meta, err := value.Metadata()
	_ = value.Close()
	if err != nil {
		return nil, err
	}
	dims := meta.Shape().Dims()
	if len(dims) != 4 {
		return nil, fmt.Errorf("%w: patch input %v, want [batch, C, H, W]", errs.ErrInvalidShape, dims)
	}
	batch := dims[0]
	projected, err := p.Conv.Forward(ctx, input)
	if err != nil {
		return nil, err
	}
	transposed, err := nn.Transpose(ctx, projected, 0, 2, 3, 1)
	if err != nil {
		return nil, err
	}
	return nn.Reshape(ctx, transposed, batch, p.GridH*p.GridW, p.HiddenDim)
}

// VisionEncoderConfig mengonfigurasi encoder vision lengkap.
type VisionEncoderConfig struct {
	Height          int64
	Width           int64
	PatchSize       int64
	InChannels      int64
	HiddenDim       int64
	Layers          int64
	QueryHeads      int64
	KeyValueHeads   int64
	HeadDim         int64
	IntermediateDim int64 // 0 = 4*HiddenDim
	Norm            string
	FeedForward     string
	Position        string // "learned", "rope", atau "none" (kosong = learned)
	DType           dtype.DType
	RNG             *rand.Rand
}

// Validate memeriksa konfigurasi encoder dengan validasi ModelConfig
// transformer (divisibilitas kepala, dtype, positif) pada jumlah patch
// sebagai konteks.
func (c VisionEncoderConfig) Validate() error {
	patch := PatchEmbeddingConfig{
		Height: c.Height, Width: c.Width, PatchSize: c.PatchSize,
		InChannels: c.InChannels, HiddenDim: c.HiddenDim, DType: c.DType,
	}
	if err := patch.Validate(); err != nil {
		return err
	}
	numPatches := patch.numPatches()
	modelCfg := transformer.ModelConfig{
		VocabularySize: 1, HiddenDim: c.HiddenDim, Layers: c.Layers,
		QueryHeads: c.QueryHeads, KeyValueHeads: c.KeyValueHeads, HeadDim: c.HeadDim,
		IntermediateDim: c.IntermediateDim, MaxSeqLen: numPatches, DType: c.DType,
	}
	switch c.Position {
	case "", "learned":
		modelCfg.Position = transformer.ComponentPositionLearned
	case "rope":
		modelCfg.Position = transformer.ComponentPositionRoPE
	case "none":
		modelCfg.Position = transformer.ComponentPositionNone
	default:
		return fmt.Errorf("%w: unknown vision position %q", errs.ErrInvalidArgument, c.Position)
	}
	return modelCfg.Validate()
}

func (c VisionEncoderConfig) resolvedPosition() string {
	if c.Position == "" {
		return "learned"
	}
	return c.Position
}

// VisionEncoder adalah encoder vision: patch embedding, posisi, tumpukan
// encoder transformer, dan mean-pooling atas token patch.
type VisionEncoder struct {
	*nn.ModuleBase
	Patch    *PatchEmbedding
	Position *transformer.LearnedPositionEmbedding
	Stack    *transformer.Stack
	config   VisionEncoderConfig
}

// NewVisionEncoder membuat encoder vision dari konfigurasi tervalidasi.
func NewVisionEncoder(name string, cfg VisionEncoderConfig) (*VisionEncoder, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	base, err := nn.NewModule(name)
	if err != nil {
		return nil, err
	}
	var patch *PatchEmbedding
	var position *transformer.LearnedPositionEmbedding
	// fail menutup patch/position yang sudah dibuat walau belum
	// terdaftar di base (registrasi terjadi sesudah stack berhasil):
	// base.Close hanya menutup anak yang sudah terdaftar, sehingga
	// tanpa ini modul yang dibuat sebelum kegagalan stack bocor.
	fail := func(err error) (*VisionEncoder, error) {
		if patch != nil {
			_ = patch.Close()
		}
		if position != nil {
			_ = position.Close()
		}
		_ = base.Close()
		return nil, err
	}
	rng := cfg.RNG
	if rng == nil {
		rng = nn.NewRNG(1)
	}
	patchCfg := PatchEmbeddingConfig{
		Height: cfg.Height, Width: cfg.Width, PatchSize: cfg.PatchSize,
		InChannels: cfg.InChannels, HiddenDim: cfg.HiddenDim, DType: cfg.DType, RNG: rng,
	}
	patch, err = NewPatchEmbedding("patch", patchCfg)
	if err != nil {
		return fail(err)
	}
	numPatches := patch.NumPatches()
	if cfg.resolvedPosition() == "learned" {
		position, err = transformer.NewLearnedPositionEmbedding("position", numPatches, cfg.HiddenDim, cfg.DType, rng)
		if err != nil {
			return fail(err)
		}
	}
	attentionPosition := ""
	attentionMaxSeq := int64(0)
	if cfg.resolvedPosition() == "rope" {
		attentionPosition = "rope"
		attentionMaxSeq = numPatches
	}
	intermediate := cfg.IntermediateDim
	if intermediate == 0 {
		intermediate = 4 * cfg.HiddenDim
	}
	headDim := cfg.HeadDim
	if headDim == 0 {
		headDim = cfg.HiddenDim / cfg.QueryHeads
	}
	blockCfg := transformer.BlockConfig{
		Attention: transformer.AttentionConfig{
			ModelDim: cfg.HiddenDim, QueryHeads: cfg.QueryHeads, KeyValueHeads: cfg.KeyValueHeads,
			HeadDim: headDim, Causal: false, DType: cfg.DType, RNG: rng,
			Position: attentionPosition, MaxSeqLen: attentionMaxSeq,
		},
		HiddenDim:   intermediate,
		Norm:        cfg.Norm,
		FeedForward: cfg.FeedForward,
	}
	stack, err := transformer.NewEncoderStack("encoder", blockCfg, int(cfg.Layers))
	if err != nil {
		return fail(err)
	}
	encoder := &VisionEncoder{ModuleBase: base, Patch: patch, Position: position, Stack: stack, config: cfg}
	children := []nn.Module{patch, stack}
	if position != nil {
		children = []nn.Module{patch, position, stack}
	}
	for _, child := range children {
		if err := base.RegisterModule(child); err != nil {
			return fail(err)
		}
	}
	return encoder, nil
}

// Config mengembalikan konfigurasi encoder.
func (e *VisionEncoder) Config() VisionEncoderConfig { return e.config }

// Forward menjalankan encoder pada citra [batch, C, H, W] sesuai config
// dan menghasilkan vektor pooled [batch, hidden].
func (e *VisionEncoder) Forward(ctx *nn.Context, input *autograd.Variable) (*autograd.Variable, error) {
	if e == nil || e.ModuleBase == nil || ctx == nil || ctx.Tape == nil {
		return nil, errs.ErrInvalidArgument
	}
	tokens, err := e.Patch.Forward(ctx, input)
	if err != nil {
		return nil, err
	}
	if e.Position != nil {
		tokens, err = e.Position.Forward(ctx, tokens)
		if err != nil {
			return nil, err
		}
	}
	encoded, err := e.Stack.Forward(ctx, tokens, nil)
	if err != nil {
		return nil, err
	}
	return transformer.MeanPoolTime(ctx, encoded)
}
