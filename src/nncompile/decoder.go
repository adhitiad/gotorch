package nncompile

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/transformer"
)

// CausalDecoderBlock menurunkan satu *transformer.CausalDecoderBlock
// dalam urutan eager pra-norm yang sama: Norm1 -> attention kausal
// (GQA + RoPE melalui DecoderAttention) -> residual -> Norm2 ->
// SwiGLU -> residual. Urutan ini berbeda dari EncoderBlock dan tidak
// boleh disalin darinya. Jalur full-forward ini menolak inputs yang
// membawa KV tercache; langkah inkremental memakai
// CausalDecoderBlockWithKV (TASK_33 T33.3).
func (b *Builder) CausalDecoderBlock(block *transformer.CausalDecoderBlock, input *compiler.Value, inputs *DecoderGraphInputs) *compiler.Value {
	return b.causalDecoderBlock(block, input, inputs, 0, nil)
}

// CausalDecoderBlockWithKV menurunkan satu blok kausal untuk langkah
// KV (prefill atau decode): pada spesialisasi decode, KV tercache
// layer ke-layerIndex dari inputs digabung dengan proyeksi baru di
// dalam graph; nilai key/value penuh (layout KV-head) dikembalikan
// sebagai output graph berikutnya. Tanpa KV inputs pada inputs,
// langkah ini adalah prefill dan nilai penuh adalah proyeksi baru.
// Masker padding pada inputs ditolak, sama seperti ForwardWithKV eager.
func (b *Builder) CausalDecoderBlockWithKV(block *transformer.CausalDecoderBlock, input *compiler.Value, inputs *DecoderGraphInputs, layerIndex int) (output, fullKey, fullValue *compiler.Value) {
	if !b.ready() {
		return nil, nil, nil
	}
	var kv kvAttentionOutputs
	output = b.causalDecoderBlock(block, input, inputs, layerIndex, &kv)
	if output == nil {
		return nil, nil, nil
	}
	return output, kv.Key, kv.Value
}

func (b *Builder) causalDecoderBlock(block *transformer.CausalDecoderBlock, input *compiler.Value, inputs *DecoderGraphInputs, layerIndex int, kvOut *kvAttentionOutputs) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if block == nil || block.Attention == nil || block.Norm1 == nil || block.Norm2 == nil {
		return b.fail(fmt.Errorf("%w: nil transformer CausalDecoderBlock or components", errs.ErrInvalidArgument))
	}
	if inputs == nil || inputs.RopeCosine == nil || inputs.RopeSine == nil {
		return b.fail(fmt.Errorf("%w: causal decoder block requires decoder graph inputs with RoPE cosine/sine", errs.ErrInvalidArgument))
	}
	if kvOut == nil && (len(inputs.KVKeys) > 0 || len(inputs.KVValues) > 0) {
		return b.fail(fmt.Errorf("%w: incremental KV decode inputs require CausalDecoderBlockWithKV (TASK_33 T33.3)", errs.ErrUnsupportedOperation))
	}
	if kvOut != nil && inputs.PaddingMask != nil {
		return b.fail(fmt.Errorf("%w: padding mask is not supported with KV-cache decoder lowering", errs.ErrUnsupportedOperation))
	}
	if kvOut != nil && inputs.AttentionMask != nil && len(inputs.KVKeys) == 0 {
		return b.fail(fmt.Errorf("%w: bucketed attention mask requires cached KV inputs (decode specialization)", errs.ErrInvalidArgument))
	}
	if kvOut == nil && inputs.AttentionMask != nil {
		return b.fail(fmt.Errorf("%w: bucketed attention mask is not supported without KV-cache lowering; use CausalDecoderBlockWithKV", errs.ErrUnsupportedOperation))
	}
	swiglu, ok := block.FeedForwardModule.(*transformer.SwiGLU)
	if !ok {
		return b.fail(fmt.Errorf("%w: causal decoder feed-forward type %T has no lowering (want *transformer.SwiGLU)", errs.ErrUnsupportedOperation, block.FeedForwardModule))
	}
	normalized := b.Norm(block.Norm1, input)
	if normalized == nil {
		return nil
	}
	var attended, fullKey, fullValue *compiler.Value
	if kvOut != nil {
		var cachedKey, cachedValue *compiler.Value
		if len(inputs.KVKeys) > 0 {
			if len(inputs.KVValues) != len(inputs.KVKeys) {
				return b.fail(fmt.Errorf("%w: decoder KV inputs have %d keys and %d values", errs.ErrInvalidArgument, len(inputs.KVKeys), len(inputs.KVValues)))
			}
			if layerIndex < 0 || layerIndex >= len(inputs.KVKeys) {
				return b.fail(fmt.Errorf("%w: decoder KV layer index %d outside %d KV inputs", errs.ErrInvalidArgument, layerIndex, len(inputs.KVKeys)))
			}
			cachedKey, cachedValue = inputs.KVKeys[layerIndex], inputs.KVValues[layerIndex]
		}
		if inputs.AttentionMask != nil {
			// Jalur terbucket (ADR-0022): masker lengkap dari inputs
			// menggantikan masker kausal bake-in di setiap layer.
			attended, fullKey, fullValue = b.DecoderAttentionWithKVAndAttentionMask(block.Attention, normalized, cachedKey, cachedValue, inputs.RopeCosine, inputs.RopeSine, inputs.AttentionMask)
		} else {
			attended, fullKey, fullValue = b.DecoderAttentionWithKV(block.Attention, normalized, cachedKey, cachedValue, inputs.RopeCosine, inputs.RopeSine)
		}
	} else {
		attended = b.DecoderAttention(block.Attention, normalized, normalized, normalized, inputs.PaddingMask, inputs.RopeCosine, inputs.RopeSine)
	}
	if attended == nil {
		return nil
	}
	residual := b.Add(input, attended)
	if residual == nil {
		return nil
	}
	normalized = b.Norm(block.Norm2, residual)
	if normalized == nil {
		return nil
	}
	projected := b.SwiGLU(swiglu, normalized)
	if projected == nil {
		return nil
	}
	out := b.Add(residual, projected)
	if out != nil && kvOut != nil {
		kvOut.Key = fullKey
		kvOut.Value = fullValue
	}
	return out
}

// decoderKVOutputs menampung nilai key/value penuh per layer dari
// lowering model mode KV, dalam urutan layer model.
type decoderKVOutputs struct {
	Keys   []*compiler.Value
	Values []*compiler.Value
}

// DecoderModel menurunkan *transformer.DecoderOnlyModel penuh untuk
// satu DecoderLoweringContract full-forward: embedding token (gather
// atas parameter seeded embedding.weight), tumpukan blok kausal, norm
// akhir, dan LM head sebagai matmul dengan transpose bobot head
// (parameter seeded yang sama dengan embedding pada mode tied). Semua
// validasi kontrak terhadap model dilakukan sebelum nilai graph
// pertama dibuat, dan setiap kegagalan lowering dicatat builder tanpa
// graph parsial yang dapat diterbitkan (Build tetap atomik).
// Spesialisasi decode inkremental (KVLength > SeqLen) ditolak di
// jalur ini; langkah KV memakai DecoderModelWithKV (TASK_33 T33.3).
func (b *Builder) DecoderModel(model *transformer.DecoderOnlyModel, contract DecoderLoweringContract, inputs *DecoderGraphInputs) *compiler.Value {
	return b.decoderModelCore(model, contract, inputs, false, nil)
}

// DecoderModelWithKV menurunkan satu langkah decoder dengan cache KV
// untuk DecoderLoweringContract apa pun: pada prefill (KVLength ==
// SeqLen) nilai key/value per layer adalah proyeksi token baru; pada
// decode (KVLength > SeqLen) KV tercache dari inputs digabung dengan
// proyeksi baru melalui op concat di dalam graph. Nilai penuh per
// layer dikembalikan sebagai output graph berikutnya — bentuknya
// kontigu [batch, kvHeads, kvLength, headDim] dan merupakan
// materialisasi K/V biasa, bukan kernel paged-attention. Masker
// padding ditolak pada jalur ini, sama seperti ForwardWithKV eager.
func (b *Builder) DecoderModelWithKV(model *transformer.DecoderOnlyModel, contract DecoderLoweringContract, inputs *DecoderGraphInputs) (logits *compiler.Value, kvKeys, kvValues []*compiler.Value) {
	if !b.ready() {
		return nil, nil, nil
	}
	var kv decoderKVOutputs
	logits = b.decoderModelCore(model, contract, inputs, true, &kv)
	if logits == nil {
		return nil, nil, nil
	}
	return logits, kv.Keys, kv.Values
}

func (b *Builder) decoderModelCore(model *transformer.DecoderOnlyModel, contract DecoderLoweringContract, inputs *DecoderGraphInputs, withKV bool, kvOut *decoderKVOutputs) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if model == nil {
		return b.fail(fmt.Errorf("%w: nil transformer DecoderOnlyModel", errs.ErrInvalidArgument))
	}
	if err := contract.Validate(); err != nil {
		return b.fail(err)
	}
	if inputs == nil || inputs.Tokens == nil || inputs.RopeCosine == nil || inputs.RopeSine == nil || inputs.Parameters == nil {
		return b.fail(fmt.Errorf("%w: decoder model lowering requires graph inputs from LowerInputs", errs.ErrInvalidArgument))
	}
	if withKV && kvOut == nil {
		kvOut = &decoderKVOutputs{}
	}
	if contract.Specialization.IsDecode() && !withKV {
		return b.fail(fmt.Errorf("%w: decode specialization requires DecoderModelWithKV (TASK_33 T33.3)", errs.ErrUnsupportedOperation))
	}
	if withKV {
		if inputs.PaddingMask != nil || contract.Specialization.HasPaddingMask {
			return b.fail(fmt.Errorf("%w: padding mask is not supported with KV-cache decoder lowering", errs.ErrUnsupportedOperation))
		}
		if inputs.AttentionMask != nil && contract.Specialization.KVCapacity <= 0 {
			return b.fail(fmt.Errorf("%w: bucketed attention mask input requires a bucketed specialization (kv_capacity > 0, ADR-0022)", errs.ErrInvalidArgument))
		}
		if inputs.AttentionMask == nil && contract.Specialization.KVCapacity > 0 {
			return b.fail(fmt.Errorf("%w: bucketed specialization requires the attention mask graph input from LowerInputs", errs.ErrInvalidArgument))
		}
		if contract.Specialization.IsDecode() {
			if len(inputs.KVKeys) != len(model.Blocks) || len(inputs.KVValues) != len(model.Blocks) {
				return b.fail(fmt.Errorf("%w: decode specialization requires one KV key/value graph input per layer, got %d/%d for %d layers", errs.ErrInvalidArgument, len(inputs.KVKeys), len(inputs.KVValues), len(model.Blocks)))
			}
			for layer := range inputs.KVKeys {
				if inputs.KVKeys[layer] == nil || inputs.KVValues[layer] == nil {
					return b.fail(fmt.Errorf("%w: decoder KV input layer %d is nil", errs.ErrInvalidArgument, layer))
				}
			}
		} else if len(inputs.KVKeys) > 0 || len(inputs.KVValues) > 0 {
			return b.fail(fmt.Errorf("%w: full-forward specialization must not carry KV graph inputs", errs.ErrInvalidArgument))
		}
	}
	if model.Descriptor().Kind != transformer.ArchitectureKindDecoderOnly {
		return b.fail(fmt.Errorf("%w: decoder model lowering requires a decoder-only architecture descriptor", errs.ErrInvalidArgument))
	}
	if model.Embedding == nil {
		return b.fail(fmt.Errorf("%w: decoder model has no token embedding", errs.ErrInvalidState))
	}
	if model.Position != nil {
		return b.fail(fmt.Errorf("%w: decoder model positional module %T is not the RoPE contract position", errs.ErrUnsupportedOperation, model.Position))
	}
	if model.Head == nil {
		return b.fail(fmt.Errorf("%w: decoder lowering contract requires an LM head", errs.ErrUnsupportedOperation))
	}
	if model.Head.WeightParameter() == nil {
		return b.fail(fmt.Errorf("%w: packed LM head projector has no dense lowering in this revision", errs.ErrUnsupportedOperation))
	}

	arch := contract.Architecture
	cfg := model.ResolvedConfig()
	effectiveKVHeads := cfg.KeyValueHeads
	if effectiveKVHeads == 0 {
		effectiveKVHeads = cfg.QueryHeads
	}
	effectiveHeadDim := cfg.HeadDim
	if effectiveHeadDim == 0 && cfg.QueryHeads > 0 {
		effectiveHeadDim = cfg.HiddenDim / cfg.QueryHeads
	}
	effectiveTheta := cfg.RoPETheta
	if effectiveTheta == 0 {
		effectiveTheta = 10000
	}
	effectiveTie := model.Descriptor().TiedWeights
	if cfg.TieWeights != nil {
		effectiveTie = *cfg.TieWeights
	}
	if model.Head.Tied() {
		effectiveTie = true
	}
	mismatches := []struct {
		name string
		got  int64
		want int64
	}{
		{"vocabulary_size", cfg.VocabularySize, arch.VocabularySize},
		{"hidden_dim", cfg.HiddenDim, arch.HiddenDim},
		{"layers", cfg.Layers, arch.Layers},
		{"query_heads", cfg.QueryHeads, arch.QueryHeads},
		{"kv_heads", effectiveKVHeads, arch.KVHeads},
		{"head_dim", effectiveHeadDim, arch.HeadDim},
		{"max_seq_len", cfg.MaxSeqLen, arch.MaxSeqLen},
	}
	for _, mismatch := range mismatches {
		if mismatch.got != mismatch.want {
			return b.fail(fmt.Errorf("%w: decoder model %s %d does not match contract %d", errs.ErrInvalidArgument, mismatch.name, mismatch.got, mismatch.want))
		}
	}
	if cfg.IntermediateDim != 0 && cfg.IntermediateDim != arch.IntermediateDim {
		return b.fail(fmt.Errorf("%w: decoder model intermediate_dim %d does not match contract %d", errs.ErrInvalidArgument, cfg.IntermediateDim, arch.IntermediateDim))
	}
	if effectiveTheta != arch.RoPETheta {
		return b.fail(fmt.Errorf("%w: decoder model rope_theta %v does not match contract %v", errs.ErrInvalidArgument, effectiveTheta, arch.RoPETheta))
	}
	if effectiveTie != arch.TieWeights {
		return b.fail(fmt.Errorf("%w: decoder model tied weights %t does not match contract %t", errs.ErrInvalidArgument, effectiveTie, arch.TieWeights))
	}
	if cfg.DType != dtype.Invalid && cfg.DType != contract.Specialization.DType {
		return b.fail(fmt.Errorf("%w: decoder model dtype %s does not match contract dtype %s", errs.ErrUnsupportedDType, cfg.DType, contract.Specialization.DType))
	}
	for _, component := range []struct {
		name string
		got  string
		want string
	}{
		{"norm", cfg.Norm, arch.Norm},
		{"feed_forward", cfg.FeedForward, arch.FeedForward},
		{"position", cfg.Position, arch.Position},
	} {
		if component.got != component.want {
			return b.fail(fmt.Errorf("%w: decoder model %s %q does not match contract %q", errs.ErrUnsupportedOperation, component.name, component.got, component.want))
		}
	}

	embeddingTable, ok := inputs.Parameters["embedding.weight"]
	if !ok || embeddingTable == nil {
		return b.fail(fmt.Errorf("%w: decoder graph inputs missing embedding.weight parameter", errs.ErrInvalidArgument))
	}
	x := b.Gather(embeddingTable, inputs.Tokens)
	if x == nil {
		return nil
	}
	for index, block := range model.Blocks {
		if withKV {
			var kv kvAttentionOutputs
			x = b.causalDecoderBlock(block, x, inputs, index, &kv)
			if x == nil {
				return nil
			}
			kvOut.Keys = append(kvOut.Keys, kv.Key)
			kvOut.Values = append(kvOut.Values, kv.Value)
			continue
		}
		x = b.CausalDecoderBlock(block, x, inputs)
		if x == nil {
			return nil
		}
	}
	x = b.Norm(model.FinalNorm, x)
	if x == nil {
		return nil
	}
	if len(x.Shape) != 3 {
		return b.fail(fmt.Errorf("%w: decoder hidden states rank %d, want rank 3 [batch, seq, hidden]", errs.ErrInvalidShape, len(x.Shape)))
	}
	headKey := "lm_head.weight"
	if model.Head.Tied() {
		headKey = "embedding.weight"
	}
	headTable, ok := inputs.Parameters[headKey]
	if !ok || headTable == nil {
		return b.fail(fmt.Errorf("%w: decoder graph inputs missing %s parameter", errs.ErrInvalidArgument, headKey))
	}
	batch, seqLen, hidden := x.Shape[0], x.Shape[1], x.Shape[2]
	flat := b.Reshape(x, []int64{batch * seqLen, hidden})
	if flat == nil {
		return nil
	}
	transposed := b.Transpose(headTable, []int{1, 0})
	if transposed == nil {
		return nil
	}
	logitsFlat := b.MatMul(flat, transposed)
	if logitsFlat == nil {
		return nil
	}
	return b.Reshape(logitsFlat, []int64{batch, seqLen, arch.VocabularySize})
}
