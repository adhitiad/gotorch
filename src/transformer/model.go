package transformer

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// DecoderOnlyModel adalah model dekoder-saja lengkap: embedding token,
// posisi (terpelajar bila descriptor memintanya; RoPE diterapkan internal
// oleh attention), blok kausal, norm akhir, dan LM head opsional.
type DecoderOnlyModel struct {
	*nn.ModuleBase
	Embedding  *TokenEmbedding
	Position   *LearnedPositionEmbedding
	Blocks     []*CausalDecoderBlock
	FinalNorm  Norm
	Head       *LMHead
	config     resolvedModelConfig
	descriptor ArchitectureDescriptor
}

// NewDecoderOnlyModel membuat model dari deskriptor dan konfigurasi
// tervalidasi. Deskriptor wajib ber-kind decoder-only.
func NewDecoderOnlyModel(name string, desc ArchitectureDescriptor, cfg ModelConfig) (*DecoderOnlyModel, error) {
	if desc.Kind != ArchitectureKindDecoderOnly {
		return nil, fmt.Errorf("%w: architecture %q kind %q is not decoder-only", errs.ErrInvalidArgument, desc.ID, desc.Kind)
	}
	resolved, err := resolveModelConfig(desc, cfg)
	if err != nil {
		return nil, err
	}
	base, err := nn.NewModule(name)
	if err != nil {
		return nil, err
	}
	fail := func(err error) (*DecoderOnlyModel, error) {
		_ = base.Close()
		return nil, err
	}
	rng := modelRNG(cfg)
	embedding, err := NewTokenEmbedding("embedding", resolved.VocabularySize, resolved.HiddenDim, resolved.ElementType, rng)
	if err != nil {
		return fail(err)
	}
	position, err := buildPositionEmbedding("position", resolved, rng)
	if err != nil {
		return fail(err)
	}
	model := &DecoderOnlyModel{ModuleBase: base, Embedding: embedding, Position: position, config: resolved, descriptor: desc}
	if err := base.RegisterModule(embedding); err != nil {
		return fail(err)
	}
	if position != nil {
		if err := base.RegisterModule(position); err != nil {
			return fail(err)
		}
	}
	for i := int64(0); i < resolved.Layers; i++ {
		block, err := NewCausalDecoderBlock(fmt.Sprintf("layer%d", i), resolved.blockConfig(true, rng))
		if err != nil {
			return fail(err)
		}
		if err := base.RegisterModule(block); err != nil {
			return fail(err)
		}
		model.Blocks = append(model.Blocks, block)
	}
	finalNorm, err := newNorm("final_norm", resolved.Norm, resolved.HiddenDim, resolved.ElementType, resolved.NormEpsilon)
	if err != nil {
		return fail(err)
	}
	if err := base.RegisterModule(finalNorm); err != nil {
		return fail(err)
	}
	model.FinalNorm = finalNorm
	if resolved.HasLMHead {
		var head *LMHead
		if resolved.Tie {
			head, err = NewTiedLMHead("lm_head", embedding)
		} else {
			head, err = NewLMHead("lm_head", resolved.HiddenDim, resolved.VocabularySize, resolved.ElementType, rng)
		}
		if err != nil {
			return fail(err)
		}
		if err := base.RegisterModule(head); err != nil {
			return fail(err)
		}
		model.Head = head
	}
	return model, nil
}

// Descriptor mengembalikan deskriptor arsitektur asal model.
func (m *DecoderOnlyModel) Descriptor() ArchitectureDescriptor { return m.descriptor }

// ResolvedConfig mengembalikan konfigurasi ter-resolve yang dipakai model.
func (m *DecoderOnlyModel) ResolvedConfig() ModelConfig { return m.config.ModelConfig }

// Forward menjalankan model pada token [batch, time] int64. Hasilnya
// logits [batch, time, vocab] bila LM head terpasang, selain itu hidden
// states [batch, time, hidden].
func (m *DecoderOnlyModel) Forward(ctx *nn.Context, tokens *autograd.Variable, paddingMask []int64) (*autograd.Variable, error) {
	if m == nil || m.ModuleBase == nil || ctx == nil || ctx.Tape == nil {
		return nil, errs.ErrInvalidArgument
	}
	x, err := m.Embedding.Forward(ctx, tokens)
	if err != nil {
		return nil, err
	}
	x, err = applyPosition(ctx, m.Position, x)
	if err != nil {
		return nil, err
	}
	for _, block := range m.Blocks {
		x, err = block.Forward(ctx, x, paddingMask)
		if err != nil {
			return nil, err
		}
	}
	x, err = m.FinalNorm.Forward(ctx, x)
	if err != nil {
		return nil, err
	}
	if m.Head != nil {
		return m.Head.Forward(ctx, x)
	}
	return x, nil
}

// EncoderModel adalah model encoder lengkap: embedding, posisi, dan
// tumpukan blok encoder.
type EncoderModel struct {
	*nn.ModuleBase
	Embedding  *TokenEmbedding
	Position   *LearnedPositionEmbedding
	Stack      *Stack
	config     resolvedModelConfig
	descriptor ArchitectureDescriptor
}

// NewEncoderModel membuat model encoder dari deskriptor dan konfigurasi
// tervalidasi. Deskriptor wajib ber-kind encoder.
func NewEncoderModel(name string, desc ArchitectureDescriptor, cfg ModelConfig) (*EncoderModel, error) {
	if desc.Kind != ArchitectureKindEncoder {
		return nil, fmt.Errorf("%w: architecture %q kind %q is not encoder", errs.ErrInvalidArgument, desc.ID, desc.Kind)
	}
	resolved, err := resolveModelConfig(desc, cfg)
	if err != nil {
		return nil, err
	}
	base, err := nn.NewModule(name)
	if err != nil {
		return nil, err
	}
	fail := func(err error) (*EncoderModel, error) {
		_ = base.Close()
		return nil, err
	}
	rng := modelRNG(cfg)
	embedding, err := NewTokenEmbedding("embedding", resolved.VocabularySize, resolved.HiddenDim, resolved.ElementType, rng)
	if err != nil {
		return fail(err)
	}
	position, err := buildPositionEmbedding("position", resolved, rng)
	if err != nil {
		return fail(err)
	}
	stack, err := NewEncoderStack("encoder", resolved.blockConfig(false, rng), int(resolved.Layers))
	if err != nil {
		return fail(err)
	}
	model := &EncoderModel{ModuleBase: base, Embedding: embedding, Position: position, Stack: stack, config: resolved, descriptor: desc}
	for _, child := range []nn.Module{embedding, stack} {
		if err := base.RegisterModule(child); err != nil {
			return fail(err)
		}
	}
	if position != nil {
		if err := base.RegisterModule(position); err != nil {
			return fail(err)
		}
	}
	return model, nil
}

// Descriptor mengembalikan deskriptor arsitektur asal model.
func (m *EncoderModel) Descriptor() ArchitectureDescriptor { return m.descriptor }

// ResolvedConfig mengembalikan konfigurasi ter-resolve yang dipakai model.
func (m *EncoderModel) ResolvedConfig() ModelConfig { return m.config.ModelConfig }

// Forward menjalankan encoder pada token [batch, time] int64 dan
// menghasilkan hidden states [batch, time, hidden].
func (m *EncoderModel) Forward(ctx *nn.Context, tokens *autograd.Variable, paddingMask []int64) (*autograd.Variable, error) {
	if m == nil || m.ModuleBase == nil || ctx == nil || ctx.Tape == nil {
		return nil, errs.ErrInvalidArgument
	}
	x, err := m.Embedding.Forward(ctx, tokens)
	if err != nil {
		return nil, err
	}
	x, err = applyPosition(ctx, m.Position, x)
	if err != nil {
		return nil, err
	}
	return m.Stack.Forward(ctx, x, paddingMask)
}
