package audio

import (
	"fmt"
	"math/rand"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/transformer"
)

// AudioEncoderConfig mengonfigurasi encoder audio atas fitur frame
// (misalnya mel spectrogram) sebagai urutan token.
type AudioEncoderConfig struct {
	NumMels         int64
	MaxFrames       int64
	HiddenDim       int64
	Layers          int64
	QueryHeads      int64
	KeyValueHeads   int64
	HeadDim         int64
	IntermediateDim int64 // 0 = 4*HiddenDim
	Norm            string
	FeedForward     string
	DType           dtype.DType
	RNG             *rand.Rand
}

// Validate memeriksa konfigurasi dengan validasi ModelConfig transformer
// (divisibilitas kepala, dtype, dimensi) pada konteks MaxFrames.
func (c AudioEncoderConfig) Validate() error {
	if c.NumMels <= 0 || c.MaxFrames <= 0 {
		return fmt.Errorf("%w: num mels and max frames must be positive", errs.ErrInvalidShape)
	}
	modelCfg := transformer.ModelConfig{
		VocabularySize: 1, HiddenDim: c.HiddenDim, Layers: c.Layers,
		QueryHeads: c.QueryHeads, KeyValueHeads: c.KeyValueHeads, HeadDim: c.HeadDim,
		IntermediateDim: c.IntermediateDim, MaxSeqLen: c.MaxFrames,
		Norm: c.Norm, FeedForward: c.FeedForward, Position: transformer.ComponentPositionLearned,
		DType: c.DType,
	}
	return modelCfg.Validate()
}

// AudioEncoder memproyeksikan fitur frame menjadi token, menambahkan posisi
// terpelajar, menjalankan tumpukan encoder, dan mean-pooling atas waktu.
type AudioEncoder struct {
	*nn.ModuleBase
	Project  *nn.Linear
	Position *transformer.LearnedPositionEmbedding
	Stack    *transformer.Stack
	config   AudioEncoderConfig
}

// NewAudioEncoder membuat encoder audio dari konfigurasi tervalidasi.
func NewAudioEncoder(name string, cfg AudioEncoderConfig) (*AudioEncoder, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	base, err := nn.NewModule(name)
	if err != nil {
		return nil, err
	}
	fail := func(err error) (*AudioEncoder, error) {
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
	project, err := nn.NewLinear("project", nn.LinearConfig{
		In: cfg.NumMels, Out: cfg.HiddenDim, DType: elementType, Bias: true, RNG: rng,
	})
	if err != nil {
		return fail(err)
	}
	if err := base.RegisterModule(project); err != nil {
		_ = project.Close()
		return fail(err)
	}
	position, err := transformer.NewLearnedPositionEmbedding("position", cfg.MaxFrames, cfg.HiddenDim, elementType, rng)
	if err != nil {
		return fail(err)
	}
	if err := base.RegisterModule(position); err != nil {
		_ = position.Close()
		return fail(err)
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
			HeadDim: headDim, Causal: false, DType: elementType, RNG: rng,
		},
		HiddenDim:   intermediate,
		Norm:        cfg.Norm,
		FeedForward: cfg.FeedForward,
	}
	stack, err := transformer.NewEncoderStack("encoder", blockCfg, int(cfg.Layers))
	if err != nil {
		return fail(err)
	}
	if err := base.RegisterModule(stack); err != nil {
		_ = stack.Close()
		return fail(err)
	}
	encoder := &AudioEncoder{ModuleBase: base, Project: project, Position: position, Stack: stack, config: cfg}
	return encoder, nil
}

// Config mengembalikan konfigurasi encoder.
func (e *AudioEncoder) Config() AudioEncoderConfig { return e.config }

// Forward menjalankan encoder pada fitur [batch, frames, numMels] dan
// menghasilkan vektor pooled [batch, hidden].
func (e *AudioEncoder) Forward(ctx *nn.Context, features *autograd.Variable) (*autograd.Variable, error) {
	if e == nil || e.ModuleBase == nil || ctx == nil || ctx.Tape == nil {
		return nil, errs.ErrInvalidArgument
	}
	value, err := features.Value()
	if err != nil {
		return nil, err
	}
	dims, _, err := func() ([]int64, dtype.DType, error) {
		meta, merr := value.Metadata()
		if merr != nil {
			return nil, dtype.Invalid, merr
		}
		return meta.Shape().Dims(), meta.DType(), nil
	}()
	_ = value.Close()
	if err != nil {
		return nil, err
	}
	if len(dims) != 3 || dims[2] != e.config.NumMels {
		return nil, fmt.Errorf("%w: audio features %v, want [batch, frames, %d]", errs.ErrInvalidShape, dims, e.config.NumMels)
	}
	batch, frames := dims[0], dims[1]
	flat, err := nn.Reshape(ctx, features, batch*frames, e.config.NumMels)
	if err != nil {
		return nil, err
	}
	projected, err := e.Project.Forward(ctx, flat)
	if err != nil {
		return nil, err
	}
	sequence, err := nn.Reshape(ctx, projected, batch, frames, e.config.HiddenDim)
	if err != nil {
		return nil, err
	}
	sequence, err = e.Position.Forward(ctx, sequence)
	if err != nil {
		return nil, err
	}
	encoded, err := e.Stack.Forward(ctx, sequence, nil)
	if err != nil {
		return nil, err
	}
	return transformer.MeanPoolTime(ctx, encoded)
}
