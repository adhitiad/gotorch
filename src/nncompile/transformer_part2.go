package nncompile

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/transformer"
)

// DecoderAttentionWithKV menurunkan satu langkah self-attention
// decoder dengan cache KV (GQA/MQA + RoPE + mask kausal sadar-offset):
// hanya input token baru yang diproyeksikan dan dirotasi RoPE dengan
// irisan cosine/sine token baru; bila cachedKey/cachedValue diberikan
// (keduanya wajib bersamaan), key/value baru digabung di belakangnya
// sepanjang axis sequence melalui op concat, sehingga nilai penuh
// yang dikembalikan berbentuk [batch, kvHeads, cached+baru, headDim].
// Bila keduanya nil, langkah ini adalah prefill dan nilai penuh sama
// dengan proyeksi baru. Masker padding tidak didukung pada jalur ini,
// persis ForwardWithKV eager. Penggabungan mewujudkan materialisasi
// tensor K/V kontigu di dalam graph — bukan kernel paged-attention.
func (b *Builder) DecoderAttentionWithKV(attn *transformer.MultiHeadAttention, input, cachedKey, cachedValue, cosine, sine *compiler.Value) (attended, fullKey, fullValue *compiler.Value) {
	if !b.ready() {
		return nil, nil, nil
	}
	if attn == nil {
		b.fail(fmt.Errorf("%w: nil transformer MultiHeadAttention", errs.ErrInvalidArgument))
		return nil, nil, nil
	}
	if input == nil || cosine == nil || sine == nil {
		b.fail(fmt.Errorf("%w: decoder KV attention requires input/cosine/sine graph values", errs.ErrInvalidArgument))
		return nil, nil, nil
	}
	if (cachedKey == nil) != (cachedValue == nil) {
		b.fail(fmt.Errorf("%w: decoder KV attention requires cached key and value together", errs.ErrInvalidArgument))
		return nil, nil, nil
	}
	if attn.Rotary == nil {
		b.fail(fmt.Errorf("%w: decoder KV attention requires RoPE-positioned attention", errs.ErrUnsupportedOperation))
		return nil, nil, nil
	}
	var kv kvAttentionOutputs
	attended = b.multiHeadAttentionCore(attn, input, input, input, nil, nil, cosine, sine, true, cachedKey, cachedValue, &kv)
	if attended == nil {
		return nil, nil, nil
	}
	return attended, kv.Key, kv.Value
}

// DecoderAttentionWithKVAndAttentionMask sama dengan
// DecoderAttentionWithKV tetapi skor atensi ditambah masker atensi
// lengkap (aditif) yang disediakan sebagai nilai graph `attentionMask`
// berbentuk [batch, 1, queryLength, keyLengthTotal], dan TIDAK ada
// masker kausal bake-in yang ditambahkan. Ini adalah jalur terbucket
// ADR-0022: pemanggil (sesi decoder) menyediakan masker per langkah yang
// sudah mencakup kausalitas absolut dan penyembunyian kunci padding
// internal, sehingga satu graph statis melayani banyak panjang sejati.
// Masker wajib nil hanya bila pemanggil memakai jalur exact; dengan
// cache, masker lengkap adalah satu-satunya sumber semantik masker.
func (b *Builder) DecoderAttentionWithKVAndAttentionMask(attn *transformer.MultiHeadAttention, input, cachedKey, cachedValue, cosine, sine, attentionMask *compiler.Value) (attended, fullKey, fullValue *compiler.Value) {
	if !b.ready() {
		return nil, nil, nil
	}
	if attn == nil {
		b.fail(fmt.Errorf("%w: nil transformer MultiHeadAttention", errs.ErrInvalidArgument))
		return nil, nil, nil
	}
	if input == nil || cosine == nil || sine == nil || attentionMask == nil {
		b.fail(fmt.Errorf("%w: decoder bucketed KV attention requires input/cosine/sine/attention-mask graph values", errs.ErrInvalidArgument))
		return nil, nil, nil
	}
	if (cachedKey == nil) != (cachedValue == nil) {
		b.fail(fmt.Errorf("%w: decoder KV attention requires cached key and value together", errs.ErrInvalidArgument))
		return nil, nil, nil
	}
	if attn.Rotary == nil {
		b.fail(fmt.Errorf("%w: decoder KV attention requires RoPE-positioned attention", errs.ErrUnsupportedOperation))
		return nil, nil, nil
	}
	var kv kvAttentionOutputs
	attended = b.multiHeadAttentionCore(attn, input, input, input, nil, attentionMask, cosine, sine, true, cachedKey, cachedValue, &kv)
	if attended == nil {
		return nil, nil, nil
	}
	return attended, kv.Key, kv.Value
}

func (b *Builder) multiHeadAttentionCore(attn *transformer.MultiHeadAttention, query, key, value *compiler.Value, hostPaddingMask []int64, graphMask, cosine, sine *compiler.Value, useRoPE bool, cachedKey, cachedValue *compiler.Value, kvOut *kvAttentionOutputs) *compiler.Value {
	queryProj := b.linearProjector(attn.Query, "attention query")
	if queryProj == nil {
		return nil
	}
	keyProj := b.linearProjector(attn.Key, "attention key")
	if keyProj == nil {
		return nil
	}
	valueProj := b.linearProjector(attn.Value, "attention value")
	if valueProj == nil {
		return nil
	}
	outputProj := b.linearProjector(attn.Output, "attention output")
	if outputProj == nil {
		return nil
	}
	modelDim := attn.ModelDim()
	if modelDim <= 0 {
		return b.fail(fmt.Errorf("%w: attention modelDim %d invalid", errs.ErrInvalidShape, modelDim))
	}
	if !b.sequenceValue("attention query", query, modelDim) || !b.sequenceValue("attention key", key, modelDim) || !b.sequenceValue("attention value", value, modelDim) {
		return nil
	}
	batch, queryLength, newKeyLength := query.Shape[0], query.Shape[1], key.Shape[1]
	if key.Shape[0] != batch || value.Shape[0] != batch || value.Shape[1] != newKeyLength {
		return b.fail(fmt.Errorf("%w: attention shapes query=%v key=%v value=%v batch/key-length mismatch", errs.ErrInvalidShape, query.Shape, key.Shape, value.Shape))
	}
	if query.DType != key.DType || key.DType != value.DType {
		return b.fail(fmt.Errorf("%w: attention dtypes %s/%s/%s must match", errs.ErrUnsupportedDType, query.DType, key.DType, value.DType))
	}
	// keyLength adalah total kunci setelah cache digabung; startPos
	// adalah panjang cache (0 tanpa cache) dan menggeser mask kausal.
	startPos := int64(0)
	keyLength := newKeyLength
	if cachedKey != nil || cachedValue != nil {
		if cachedKey == nil || cachedValue == nil {
			return b.fail(fmt.Errorf("%w: cached key/value must be supplied together", errs.ErrInvalidArgument))
		}
		if len(hostPaddingMask) > 0 {
			return b.fail(fmt.Errorf("%w: padding masks are not supported with KV-cache attention lowering", errs.ErrUnsupportedOperation))
		}
		// graphMask dengan cache berarti masker atensi lengkap jalur
		// terbucket (ADR-0022): diterima di sini dan diterapkan tanpa
		// masker kausal bake-in pada cabang aplikasi masker di bawah.
		// Jalur ini sebelumnya menolak semua graphMask dengan cache,
		// sehingga tidak ada perilaku lama yang berubah.
		for _, cachedEntry := range []struct {
			name  string
			value *compiler.Value
		}{{"cached key", cachedKey}, {"cached value", cachedValue}} {
			if !b.checkValue(cachedEntry.value, cachedEntry.name) {
				return nil
			}
			shape := cachedEntry.value.Shape
			if len(shape) != 4 || shape[0] != batch || shape[1] != attn.KVHeads || shape[2] <= 0 || shape[3] != attn.HeadDim {
				return b.fail(fmt.Errorf("%w: %s shape %v, want [batch=%d kvHeads=%d cachedLength>0 headDim=%d]", errs.ErrInvalidShape, cachedEntry.name, shape, batch, attn.KVHeads, attn.HeadDim))
			}
			if cachedEntry.value.DType != query.DType {
				return b.fail(fmt.Errorf("%w: %s dtype %s != attention dtype %s (no implicit promotion)", errs.ErrUnsupportedDType, cachedEntry.name, cachedEntry.value.DType, query.DType))
			}
		}
		if cachedKey.Shape[2] != cachedValue.Shape[2] {
			return b.fail(fmt.Errorf("%w: cached key/value lengths %d/%d mismatch", errs.ErrInvalidShape, cachedKey.Shape[2], cachedValue.Shape[2]))
		}
		startPos = cachedKey.Shape[2]
		keyLength = startPos + newKeyLength
	}
	if len(hostPaddingMask) > 0 {
		if int64(len(hostPaddingMask)) != batch*newKeyLength {
			return b.fail(fmt.Errorf("%w: padding mask has %d values, want %d", errs.ErrInvalidShape, len(hostPaddingMask), batch*newKeyLength))
		}
	}
	if graphMask == nil && cachedKey == nil {
		// Baris (batch, query) yang seluruh kunci yang diizinkan ter-mask
		// menghasilkan probabilitas nol pada eager tetapi NaN pada softmax
		// kernel compute; tolak eksplisit daripada berbeda diam-diam.
		// Pemeriksaan ini wajib memperhitungkan causal: dengan causal,
		// baris query ke-0 hanya mengizinkan kunci ke-0, sehingga masker
		// padding yang memblokir kunci awal membuat baris awalnya fully
		// masked meskipun batch memiliki kunci aktif di posisi lebih akhir.
		for batchIndex := int64(0); batchIndex < batch; batchIndex++ {
			for queryIndex := int64(0); queryIndex < queryLength; queryIndex++ {
				anyAllowed := false
				for keyIndex := int64(0); keyIndex < keyLength; keyIndex++ {
					if len(hostPaddingMask) > 0 && hostPaddingMask[batchIndex*keyLength+keyIndex] == 0 {
						continue
					}
					if attn.Causal && keyIndex > queryIndex {
						continue
					}
					anyAllowed = true
					break
				}
				if !anyAllowed {
					return b.fail(fmt.Errorf("%w: attention row batch %d query %d has every allowed key masked (no compiled softmax semantics)", errs.ErrInvalidArgument, batchIndex, queryIndex))
				}
			}
		}

	}

	project := func(lin *nn.Linear, input *compiler.Value, length, heads int64) *compiler.Value {
		flat := b.Reshape(input, []int64{batch * length, modelDim})
		if flat == nil {
			return nil
		}
		projected := b.Linear(lin, flat)
		if projected == nil {
			return nil
		}
		shaped := b.Reshape(projected, []int64{batch, length, heads, attn.HeadDim})
		if shaped == nil {
			return nil
		}
		return b.Transpose(shaped, []int{0, 2, 1, 3})
	}

	queryHeads := project(queryProj, query, queryLength, attn.QueryHeads)
	if queryHeads == nil {
		return nil
	}
	keyHeads := project(keyProj, key, newKeyLength, attn.KVHeads)
	if keyHeads == nil {
		return nil
	}
	valueHeads := project(valueProj, value, newKeyLength, attn.KVHeads)
	if valueHeads == nil {
		return nil
	}

	if useRoPE {
		queryHeads = b.RoPE(queryHeads, cosine, sine)
		if queryHeads == nil {
			return nil
		}
		keyHeads = b.RoPE(keyHeads, cosine, sine)
		if keyHeads == nil {
			return nil
		}
	}
	// Nilai penuh (layout KV-head) digabung sebelum ekspansi GQA agar
	// yang disimpan cache selalu berbentuk [batch, kvHeads, total, D]
	// persis seperti KVState eager.
	fullKeyHeads, fullValueHeads := keyHeads, valueHeads
	if cachedKey != nil {
		fullKeyHeads = b.Concat(cachedKey, keyHeads, 2)
		if fullKeyHeads == nil {
			return nil
		}
		fullValueHeads = b.Concat(cachedValue, valueHeads, 2)
		if fullValueHeads == nil {
			return nil
		}
	}
	expandedKeyHeads, expandedValueHeads := fullKeyHeads, fullValueHeads
	if attn.KVHeads != attn.QueryHeads {
		expandedKeyHeads = b.expandKVHeads(fullKeyHeads, attn.KVHeads, attn.QueryHeads)
		if expandedKeyHeads == nil {
			return nil
		}
		expandedValueHeads = b.expandKVHeads(fullValueHeads, attn.KVHeads, attn.QueryHeads)
		if expandedValueHeads == nil {
			return nil
		}
	}

	transposedKeys := b.Transpose(expandedKeyHeads, []int{0, 1, 3, 2})
	if transposedKeys == nil {
		return nil
	}
	scores := b.MatMul(queryHeads, transposedKeys)
	if scores == nil {
		return nil
	}
	scale := b.scalarConstant(query.DType, 1/math.Sqrt(float64(attn.HeadDim)))
	if scale == nil {
		return nil
	}
	scores = b.Mul(scores, scale)
	if scores == nil {
		return nil
	}

	if graphMask != nil {
		if !b.checkValue(graphMask, "decoder attention mask") {
			return nil
		}
		wantMaskShape := []int64{batch, 1, queryLength, keyLength}
		if graphMask.DType != query.DType || !equalInt64Slices(graphMask.Shape, wantMaskShape) {
			return b.fail(fmt.Errorf("%w: decoder attention mask shape/dtype %v/%s, want %v/%s", errs.ErrInvalidShape, graphMask.Shape, graphMask.DType, wantMaskShape, query.DType))
		}
		if cachedKey != nil {
			// Masker lengkap jalur terbucket: sudah mencakup kausalitas
			// absolut dan kunci padding; jangan tambahkan masker kausal
			// bake-in apa pun.
			scores = b.Add(scores, graphMask)
			if scores == nil {
				return nil
			}
		} else {
			if attn.Causal {
				maskElems, maskErr := checkedDecoderMul(queryLength, keyLength)
				if maskErr != nil {
					return b.fail(maskErr)
				}
				if maskElems > maxBucketedMaskElements {
					return b.fail(fmt.Errorf("%w: decoder causal mask elements %d exceeds limit %d", errs.ErrResourceExhausted, maskElems, maxBucketedMaskElements))
				}
				causalValues := make([]float64, int(maskElems))
				for queryIndex := int64(0); queryIndex < queryLength; queryIndex++ {
					for keyIndex := int64(0); keyIndex < keyLength; keyIndex++ {
						if keyIndex > queryIndex {
							causalValues[(queryIndex)*keyLength+keyIndex] = math.Inf(-1)
						}
					}
				}
				// Masker kausal per batch identik; broadcast dari satu batch
				// menutupi semua batch melalui aturan broadcast elementwise.
				causalMask := b.addConstantValues(query.DType, []int64{1, 1, queryLength, keyLength}, causalValues[:int(maskElems)])
				if causalMask == nil {
					return nil
				}
				scores = b.Add(scores, causalMask)
				if scores == nil {
					return nil
				}
			}
			scores = b.Add(scores, graphMask)
			if scores == nil {
				return nil
			}
		}
	} else if attn.Causal || len(hostPaddingMask) > 0 {
		maskElems, maskErr := checkedDecoderMul(queryLength, keyLength)
		if maskErr != nil {
			return b.fail(maskErr)
		}
		maskElems, maskErr = checkedDecoderMul(batch, maskElems)
		if maskErr != nil {
			return b.fail(maskErr)
		}
		if maskElems > maxBucketedMaskElements {
			return b.fail(fmt.Errorf("%w: decoder attention mask elements %d exceeds limit %d", errs.ErrResourceExhausted, maskElems, maxBucketedMaskElements))
		}
		maskValues := make([]float64, int(maskElems))
		for batchIndex := int64(0); batchIndex < batch; batchIndex++ {
			for queryIndex := int64(0); queryIndex < queryLength; queryIndex++ {
				for keyIndex := int64(0); keyIndex < keyLength; keyIndex++ {
					allowed := true
					if len(hostPaddingMask) > 0 && hostPaddingMask[batchIndex*keyLength+keyIndex] == 0 {
						allowed = false
					}
					if attn.Causal && keyIndex > startPos+queryIndex {
						allowed = false
					}
					if !allowed {
						maskValues[(batchIndex*queryLength+queryIndex)*keyLength+keyIndex] = math.Inf(-1)
					}
				}
			}
		}
		mask := b.addConstantValues(query.DType, []int64{batch, 1, queryLength, keyLength}, maskValues)
		if mask == nil {
			return nil
		}
		scores = b.Add(scores, mask)
		if scores == nil {
			return nil
		}
	}

	probabilities := b.Softmax(scores)
	if probabilities == nil {
		return nil
	}
	attended := b.MatMul(probabilities, expandedValueHeads)
	if attended == nil {
		return nil
	}
	restored := b.Transpose(attended, []int{0, 2, 1, 3})
	if restored == nil {
		return nil
	}
	flat := b.Reshape(restored, []int64{batch * queryLength, attn.QueryHeads * attn.HeadDim})
	if flat == nil {
		return nil
	}
	output := b.Linear(outputProj, flat)
	if output == nil {
		return nil
	}
	if kvOut != nil {
		kvOut.Key = fullKeyHeads
		kvOut.Value = fullValueHeads
	}
	return b.Reshape(output, []int64{batch, queryLength, modelDim})
}
