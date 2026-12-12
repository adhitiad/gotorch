package transformer

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// EncoderDecoderModel adalah model sequence-to-sequence lengkap:
// embedding sumber dan target, tumpukan encoder, blok dekoder dengan
// cross-attention ke keluaran encoder, norm akhir, dan LM head opsional.
type EncoderDecoderModel struct {
	*nn.ModuleBase
	SrcEmbedding  *TokenEmbedding
	SrcPosition   *LearnedPositionEmbedding
	TgtEmbedding  *TokenEmbedding
	TgtPosition   *LearnedPositionEmbedding
	Encoder       *Stack
	DecoderBlocks []*DecoderBlock
	FinalNorm     Norm
	Head          *LMHead
	config        resolvedModelConfig
	descriptor    ArchitectureDescriptor
}

// NewEncoderDecoderModel membuat model encoder-decoder dari deskriptor
// dan konfigurasi tervalidasi. Deskriptor wajib ber-kind encoder-decoder.
func NewEncoderDecoderModel(name string, desc ArchitectureDescriptor, cfg ModelConfig) (*EncoderDecoderModel, error) {
	if desc.Kind != ArchitectureKindEncoderDecoder {
		return nil, fmt.Errorf("%w: architecture %q kind %q is not encoder-decoder", errs.ErrInvalidArgument, desc.ID, desc.Kind)
	}
	resolved, err := resolveModelConfig(desc, cfg)
	if err != nil {
		return nil, err
	}
	base, err := nn.NewModule(name)
	if err != nil {
		return nil, err
	}
	fail := func(err error) (*EncoderDecoderModel, error) {
		_ = base.Close()
		return nil, err
	}
	rng := modelRNG(cfg)
	srcEmbedding, err := NewTokenEmbedding("src_embedding", resolved.VocabularySize, resolved.HiddenDim, resolved.ElementType, rng, resolved.SkeletonWeights)
	if err != nil {
		return fail(err)
	}
	if err := base.RegisterModule(srcEmbedding); err != nil {
		_ = srcEmbedding.Close()
		return fail(err)
	}
	tgtEmbedding, err := NewTokenEmbedding("tgt_embedding", resolved.VocabularySize, resolved.HiddenDim, resolved.ElementType, rng, resolved.SkeletonWeights)
	if err != nil {
		return fail(err)
	}
	if err := base.RegisterModule(tgtEmbedding); err != nil {
		_ = tgtEmbedding.Close()
		return fail(err)
	}
	srcPosition, err := buildPositionEmbedding("src_position", resolved, rng)
	if err != nil {
		return fail(err)
	}
	if srcPosition != nil {
		if err := base.RegisterModule(srcPosition); err != nil {
			_ = srcPosition.Close()
			return fail(err)
		}
	}
	tgtPosition, err := buildPositionEmbedding("tgt_position", resolved, rng)
	if err != nil {
		return fail(err)
	}
	if tgtPosition != nil {
		if err := base.RegisterModule(tgtPosition); err != nil {
			_ = tgtPosition.Close()
			return fail(err)
		}
	}
	encoder, err := NewEncoderStack("encoder", resolved.blockConfig(false, rng), int(resolved.Layers))
	if err != nil {
		return fail(err)
	}
	if err := base.RegisterModule(encoder); err != nil {
		_ = encoder.Close()
		return fail(err)
	}
	model := &EncoderDecoderModel{
		ModuleBase:   base,
		SrcEmbedding: srcEmbedding,
		SrcPosition:  srcPosition,
		TgtEmbedding: tgtEmbedding,
		TgtPosition:  tgtPosition,
		Encoder:      encoder,
		config:       resolved,
		descriptor:   desc,
	}
	for i := int64(0); i < resolved.Layers; i++ {
		block, err := NewDecoderBlock(fmt.Sprintf("layer%d", i), resolved.blockConfig(true, rng))
		if err != nil {
			return fail(err)
		}
		if err := base.RegisterModule(block); err != nil {
			_ = block.Close()
			return fail(err)
		}
		model.DecoderBlocks = append(model.DecoderBlocks, block)
	}
	finalNorm, err := newNorm("final_norm", resolved.Norm, resolved.HiddenDim, resolved.ElementType, resolved.NormEpsilon)
	if err != nil {
		return fail(err)
	}
	if err := base.RegisterModule(finalNorm); err != nil {
		_ = finalNorm.Close()
		return fail(err)
	}
	model.FinalNorm = finalNorm
	if resolved.HasLMHead {
		var head *LMHead
		if resolved.Tie {
			head, err = NewTiedLMHead("lm_head", tgtEmbedding)
		} else {
			headStorage, herr := skeletonStorageFor(resolved.SkeletonWeights, resolved.ElementType, resolved.VocabularySize, resolved.HiddenDim)
			if herr != nil {
				return fail(herr)
			}
			head, err = NewLMHead("lm_head", resolved.HiddenDim, resolved.VocabularySize, resolved.ElementType, rng, headStorage)
		}
		if err != nil {
			return fail(err)
		}
		if err := base.RegisterModule(head); err != nil {
			_ = head.Close()
			return fail(err)
		}
		model.Head = head
	}
	return model, nil
}

// Descriptor mengembalikan deskriptor arsitektur asal model.
func (m *EncoderDecoderModel) Descriptor() ArchitectureDescriptor { return m.descriptor }

// ResolvedConfig mengembalikan konfigurasi ter-resolve yang dipakai model.
func (m *EncoderDecoderModel) ResolvedConfig() ModelConfig { return m.config.ModelConfig }

// Forward menjalankan encoder-decoder. srcMask menandai token sumber aktif
// (konvensi sama dengan attention), tgtMask menandai token target.
// Hasilnya logits [batch, tgtTime, vocab] bila LM head terpasang, selain
// itu hidden dekoder [batch, tgtTime, hidden].
func (m *EncoderDecoderModel) Forward(ctx *nn.Context, srcTokens, tgtTokens *autograd.Variable, srcMask, tgtMask []int64) (*autograd.Variable, error) {
	if m == nil || m.ModuleBase == nil || ctx == nil || ctx.Tape == nil {
		return nil, errs.ErrInvalidArgument
	}
	src, err := m.SrcEmbedding.Forward(ctx, srcTokens)
	if err != nil {
		return nil, err
	}
	src, err = applyPosition(ctx, m.SrcPosition, src)
	if err != nil {
		return nil, err
	}
	memory, err := m.Encoder.Forward(ctx, src, srcMask)
	if err != nil {
		return nil, err
	}
	x, err := m.TgtEmbedding.Forward(ctx, tgtTokens)
	if err != nil {
		return nil, err
	}
	x, err = applyPosition(ctx, m.TgtPosition, x)
	if err != nil {
		return nil, err
	}
	for _, block := range m.DecoderBlocks {
		x, err = block.Forward(ctx, x, memory, tgtMask, srcMask)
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

// ParameterNameMap mengembalikan peta nama logis untuk model
// encoder-decoder (kunci encoder.layers.* dan decoder.layers.*).
func (m *EncoderDecoderModel) ParameterNameMap() map[string]string {
	if m == nil {
		return nil
	}
	return logicalParameterNames(m, ArchitectureKindEncoderDecoder, m.Head != nil && m.Head.Tied())
}
