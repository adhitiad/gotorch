package transformer

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// ForwardWithKV menjalankan self-attention inkremental untuk satu langkah
// decode/prefill (T30.1): hanya input baru yang diproyeksikan; key/value
// dari prev (bila tidak kosong) digabung di belakang key/value baru.
// prev nil atau kosong berarti prefill pertama (state baru dibangun).
// Entri next yang dikembalikan dimiliki pemanggil (biasanya KVState) dan
// hanya valid bila err nil; pada error next selalu nil dan prev tidak berubah.
func (a *MultiHeadAttention) ForwardWithKV(ctx *nn.Context, input *autograd.Variable, prev *LayerKVState) (*autograd.Variable, *LayerKVState, error) {
	if prev == nil {
		prev = &LayerKVState{}
	}
	return a.forwardCore(ctx, input, input, input, nil, prev, prevSeqLen(prev))
}

// forwardCore adalah implementasi bersama Forward (prev nil, startPos 0)
// dan ForwardWithKV. Dengan prev terisi, query/key/value harus variabel
// yang sama (self-attention) dan padding mask ditolak.
func (a *MultiHeadAttention) forwardCore(ctx *nn.Context, query, key, value *autograd.Variable, paddingMask []int64, prev *LayerKVState, startPos int64) (*autograd.Variable, *LayerKVState, error) {
	if a == nil || a.ModuleBase == nil || ctx == nil {
		return nil, nil, errs.ErrInvalidArgument
	}
	if prev != nil {
		if query != key || key != value {
			return nil, nil, fmt.Errorf("%w: KV-cache forward requires self-attention (query, key, value must be the same input)", errs.ErrInvalidArgument)
		}
		if len(paddingMask) > 0 {
			return nil, nil, fmt.Errorf("%w: padding mask is not supported with KV-cache forward", errs.ErrUnsupportedOperation)
		}
	}
	queryShape, queryType, err := sequenceShape(query, a.ModelDim())
	if err != nil {
		return nil, nil, err
	}
	keyShape, _, err := sequenceShape(key, a.ModelDim())
	if err != nil {
		return nil, nil, err
	}
	valueShape, _, err := sequenceShape(value, a.ModelDim())
	if err != nil {
		return nil, nil, err
	}
	if keyShape[0] != queryShape[0] || valueShape[0] != queryShape[0] ||
		valueShape[1] != keyShape[1] {
		return nil, nil, errs.ErrGradientShapeMismatch
	}
	if len(paddingMask) > 0 && int64(len(paddingMask)) != queryShape[0]*keyShape[1] {
		return nil, nil, fmt.Errorf("%w: padding mask has %d values, want %d", errs.ErrInvalidShape, len(paddingMask), queryShape[0]*keyShape[1])
	}
	batch, queryLength := queryShape[0], queryShape[1]
	queryHeads, kvHeads, headDim := a.QueryHeads, a.KVHeads, a.HeadDim
	if prev != nil {
		if err := validatePrevEntry(prev, batch, kvHeads, headDim, queryType, startPos); err != nil {
			return nil, nil, err
		}
	}
	project := func(layer Projector, input *autograd.Variable, length int64, heads int64) (*autograd.Variable, error) {
		flat, err := nn.Reshape(ctx, input, batch*length, a.ModelDim())
		if err != nil {
			return nil, err
		}
		projected, err := layer.Forward(ctx, flat)
		if err != nil {
			return nil, err
		}
		shaped, err := nn.Reshape(ctx, projected, batch, length, heads, headDim)
		if err != nil {
			return nil, err
		}
		return nn.Transpose(ctx, shaped, 0, 2, 1, 3)
	}
	queryHeadsVar, err := project(a.Query, query, queryLength, queryHeads)
	if err != nil {
		return nil, nil, err
	}
	keyHeadsVar, err := project(a.Key, key, keyShape[1], kvHeads)
	if err != nil {
		return nil, nil, err
	}
	valueHeadsVar, err := project(a.Value, value, keyShape[1], kvHeads)
	if err != nil {
		return nil, nil, err
	}
	if a.Rotary != nil {
		queryHeadsVar, err = a.Rotary.forwardWithOffset(ctx, queryHeadsVar, startPos)
		if err != nil {
			return nil, nil, err
		}
		keyHeadsVar, err = a.Rotary.forwardWithOffset(ctx, keyHeadsVar, startPos)
		if err != nil {
			return nil, nil, err
		}
	}
	keyAll, valueAll := keyHeadsVar, valueHeadsVar
	totalKeyLength := keyShape[1]
	if prev != nil && !prev.empty() {
		keyAll, err = concatCachedKV(ctx, prev.Key, keyHeadsVar)
		if err != nil {
			return nil, nil, err
		}
		valueAll, err = concatCachedKV(ctx, prev.Value, valueHeadsVar)
		if err != nil {
			return nil, nil, err
		}
		totalKeyLength = startPos + keyShape[1]
	}
	mask, err := a.attentionMask(ctx, batch, queryLength, totalKeyLength, paddingMask, queryType, startPos)
	if err != nil {
		return nil, nil, err
	}
	attended, err := nn.Attention(ctx, queryHeadsVar, keyAll, valueAll, mask)
	if err != nil {
		return nil, nil, err
	}
	restored, err := nn.Transpose(ctx, attended, 0, 2, 1, 3)
	if err != nil {
		return nil, nil, err
	}
	flat, err := nn.Reshape(ctx, restored, batch*queryLength, queryHeads*headDim)
	if err != nil {
		return nil, nil, err
	}
	output, err := a.Output.Forward(ctx, flat)
	if err != nil {
		return nil, nil, err
	}
	out, err := nn.Reshape(ctx, output, batch, queryLength, a.ModelDim())
	if err != nil {
		return nil, nil, err
	}
	if prev == nil {
		return out, nil, nil
	}
	next := &LayerKVState{}
	next.Key, err = ownedValueCopy(keyAll)
	if err != nil {
		return nil, nil, err
	}
	next.Value, err = ownedValueCopy(valueAll)
	if err != nil {
		_ = next.close()
		return nil, nil, err
	}
	return out, next, nil
}

// concatCachedKV menggabungkan tensor tercache [batch, heads, seq, headDim]
// di depan variabel baru sepanjang axis sequence. Handle cache di-retain
// lebih dulu karena variableFromTensor menutup handle yang diterimanya
// (tape menyalin nilai, jadi handle milik state tetap valid).
func concatCachedKV(ctx *nn.Context, cached *tensor.Tensor, fresh *autograd.Variable) (*autograd.Variable, error) {
	retained, err := cached.Retain()
	if err != nil {
		return nil, err
	}
	cachedVar, err := variableFromTensor(ctx, retained, false)
	if err != nil {
		return nil, err
	}
	return nn.Concat(ctx, []*autograd.Variable{cachedVar, fresh}, 2)
}

// ownedValueCopy mengembalikan salinan nilai variabel yang dimiliki
// pemanggil (Variable.Value mengembalikan Copy baru).
func ownedValueCopy(v *autograd.Variable) (*tensor.Tensor, error) {
	return v.Value()
}
