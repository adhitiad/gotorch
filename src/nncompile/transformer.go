// Lowering transformer (T29.3, diperluas T33.2/T33.3): EncoderBlock
// terpilih, blok dekoder kausal, dan model decoder-only penuh
// diturunkan beserta komponennya (termasuk RoPE dan GQA/MQA pada jalur
// dekoder serta langkah KV inkremental). Lihat matriks di SupportedOps
// dan bukti pada TASK_29.md/TASK_33.md.
package nncompile

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/transformer"
)

// linearProjector mengembalikan *nn.Linear konkret di balik Projector.
// Projector lain (mis. adapter PEFT/kuantisasi) tidak memiliki lowering
// dan ditolak eksplisit.
func (b *Builder) linearProjector(p transformer.Projector, what string) *nn.Linear {
	if !b.ready() {
		return nil
	}
	lin, ok := p.(*nn.Linear)
	if !ok {
		b.fail(fmt.Errorf("%w: %s projector type %T has no nncompile lowering (want *nn.Linear)", errs.ErrUnsupportedOperation, what, p))
		return nil
	}
	return lin
}

// sequenceValue memeriksa nilai [batch, time, modelDim] ala kontrak
// eager transformer ([batch,time] positif, dtype float32/float64).
func (b *Builder) sequenceValue(what string, v *compiler.Value, modelDim int64) bool {
	if !b.ready() {
		return false
	}
	if !b.checkValue(v, what) {
		return false
	}
	if len(v.Shape) != 3 {
		b.fail(fmt.Errorf("%w: %s rank %d, want rank 3 [batch, time, modelDim]", errs.ErrInvalidShape, what, len(v.Shape)))
		return false
	}
	if v.Shape[2] != modelDim {
		b.fail(fmt.Errorf("%w: %s last dim %d != modelDim %d", errs.ErrInvalidShape, what, v.Shape[2], modelDim))
		return false
	}
	if v.Shape[0] <= 0 || v.Shape[1] <= 0 {
		b.fail(fmt.Errorf("%w: %s batch/time must be positive, got %v", errs.ErrInvalidShape, what, v.Shape))
		return false
	}
	if v.DType != dtype.Float32 && v.DType != dtype.Float64 {
		b.fail(fmt.Errorf("%w: %s dtype %s, supported float32/float64 only", errs.ErrUnsupportedDType, what, v.DType))
		return false
	}
	return true
}

// Norm menurunkan modul normalisasi transformer (*nn.LayerNorm atau
// *nn.RMSNorm) lewat lowering komposisionalnya.
func (b *Builder) Norm(norm transformer.Norm, input *compiler.Value) *compiler.Value {
	if !b.ready() {
		return nil
	}
	switch n := norm.(type) {
	case nil:
		return b.fail(fmt.Errorf("%w: nil transformer norm", errs.ErrInvalidArgument))
	case *nn.LayerNorm:
		return b.LayerNorm(n, input)
	case *nn.RMSNorm:
		return b.RMSNorm(n, input)
	default:
		return b.fail(fmt.Errorf("%w: transformer norm type %T has no nncompile lowering", errs.ErrUnsupportedOperation, norm))
	}
}

// FeedForward menurunkan *transformer.FeedForward: reshape ratakan,
// Linear pertama, aktivasi (GELU exact ditolak builder Activation),
// Linear kedua, kembalikan ke [batch, time, modelDim].
func (b *Builder) FeedForward(f *transformer.FeedForward, input *compiler.Value) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if f == nil || f.Activation == nil {
		return b.fail(fmt.Errorf("%w: nil transformer FeedForward or activation", errs.ErrInvalidArgument))
	}
	first := b.linearProjector(f.First, "feed-forward first")
	if first == nil {
		return nil
	}
	second := b.linearProjector(f.Second, "feed-forward second")
	if second == nil {
		return nil
	}
	if !b.sequenceValue("feed-forward input", input, first.InputDim()) {
		return nil
	}
	// Kontrak eager FeedForward mengembalikan bentuk input
	// [batch, time, modelDim]; proyeksi kedua yang keluarannya bukan
	// modelDim akan gagal reshape pada eager, bukan mengubah bentuk
	// keluaran diam-diam.
	if second.OutputDim() != input.Shape[2] {
		return b.fail(fmt.Errorf("%w: feed-forward second output dim %d != input model dim %d", errs.ErrInvalidShape, second.OutputDim(), input.Shape[2]))
	}
	batch, length, modelDim := input.Shape[0], input.Shape[1], input.Shape[2]
	flat := b.Reshape(input, []int64{batch * length, modelDim})
	if flat == nil {
		return nil
	}
	hidden := b.Linear(first, flat)
	if hidden == nil {
		return nil
	}
	activated := b.Activation(f.Activation, hidden)
	if activated == nil {
		return nil
	}
	projected := b.Linear(second, activated)
	if projected == nil {
		return nil
	}
	return b.Reshape(projected, []int64{batch, length, second.OutputDim()})
}

// SwiGLU menurunkan *transformer.SwiGLU: down(silu(gate(x)) * up(x)).
func (b *Builder) SwiGLU(s *transformer.SwiGLU, input *compiler.Value) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if s == nil || s.Activation == nil {
		return b.fail(fmt.Errorf("%w: nil transformer SwiGLU or activation", errs.ErrInvalidArgument))
	}
	gate := b.linearProjector(s.Gate, "swiglu gate")
	if gate == nil {
		return nil
	}
	up := b.linearProjector(s.Up, "swiglu up")
	if up == nil {
		return nil
	}
	down := b.linearProjector(s.Down, "swiglu down")
	if down == nil {
		return nil
	}
	if !b.sequenceValue("swiglu input", input, gate.InputDim()) {
		return nil
	}
	if down.OutputDim() != input.Shape[2] {
		return b.fail(fmt.Errorf("%w: swiglu down output dim %d != input model dim %d", errs.ErrInvalidShape, down.OutputDim(), input.Shape[2]))
	}
	batch, length, modelDim := input.Shape[0], input.Shape[1], input.Shape[2]
	flat := b.Reshape(input, []int64{batch * length, modelDim})
	if flat == nil {
		return nil
	}
	gateOut := b.Linear(gate, flat)
	if gateOut == nil {
		return nil
	}
	upOut := b.Linear(up, flat)
	if upOut == nil {
		return nil
	}
	activated := b.Activation(s.Activation, gateOut)
	if activated == nil {
		return nil
	}
	gated := b.Mul(activated, upOut)
	if gated == nil {
		return nil
	}
	projected := b.Linear(down, gated)
	if projected == nil {
		return nil
	}
	return b.Reshape(projected, []int64{batch, length, down.OutputDim()})
}

// RoPE menerapkan rotasi half-split (konvensi HF rotate_half yang
// dipakai eager nn.RoPE) sebagai komposisi op yang sudah ada dalam
// layout bertumpuk [., 2, half]: paruh yang tertukar diperoleh dari
// matmul matriks swap 2x2 pada sumbu komponen, lalu
// out = x*cos + swapped*(-sin, +sin) dengan pola tanda konstanta.
// Input harus berank 4
// [batch, heads, time, headDim] dan cosine/sine berank 2
// [time, headDim/2] dengan dtype yang sama; tidak ada promosi implisit.
func (b *Builder) RoPE(input, cosine, sine *compiler.Value) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if !b.checkValue(input, "rope input") || !b.checkValue(cosine, "rope cosine") || !b.checkValue(sine, "rope sine") {
		return nil
	}
	if len(input.Shape) != 4 {
		return b.fail(fmt.Errorf("%w: rope input rank %d, want rank 4 [batch, heads, time, headDim]", errs.ErrInvalidShape, len(input.Shape)))
	}
	headDim := input.Shape[3]
	if headDim <= 0 || headDim%2 != 0 {
		return b.fail(fmt.Errorf("%w: rope head dim %d must be positive and even", errs.ErrInvalidShape, headDim))
	}
	pairs := headDim / 2
	for _, table := range []struct {
		name  string
		value *compiler.Value
	}{{"rope cosine", cosine}, {"rope sine", sine}} {
		if len(table.value.Shape) != 2 || table.value.Shape[0] != input.Shape[2] || table.value.Shape[1] != pairs {
			return b.fail(fmt.Errorf("%w: %s shape %v, want [%d %d]", errs.ErrInvalidShape, table.name, table.value.Shape, input.Shape[2], pairs))
		}
		if table.value.DType != input.DType {
			return b.fail(fmt.Errorf("%w: %s dtype %s != rope input dtype %s (no implicit promotion)", errs.ErrUnsupportedDType, table.name, table.value.DType, input.DType))
		}
	}
	batch, heads, length := input.Shape[0], input.Shape[1], input.Shape[2]
	// Layout bertumpuk [batch, heads, time, 2, pairs]: komponen 0 adalah
	// paruh pertama, komponen 1 paruh kedua. Rotasi per pasangan:
	// out1 = x1*cos - x2*sin dan out2 = x2*cos + x1*sin. Paruh yang
	// tertukar diperoleh lewat matmul matriks swap 2x2 di sumbu
	// komponen, tanpa operasi slice/concat baru.
	stacked := b.Reshape(input, []int64{batch, heads, length, 2, pairs})
	if stacked == nil {
		return nil
	}
	swapMatrix := b.addConstantValues(input.DType, []int64{1, 1, 1, 2, 2}, []float64{0, 1, 1, 0})
	if swapMatrix == nil {
		return nil
	}
	swapped := b.MatMul(swapMatrix, stacked)
	if swapped == nil {
		return nil
	}
	cosBroadcast := b.Reshape(cosine, []int64{1, 1, length, 1, pairs})
	if cosBroadcast == nil {
		return nil
	}
	sinBroadcast := b.Reshape(sine, []int64{1, 1, length, 1, pairs})
	if sinBroadcast == nil {
		return nil
	}
	signPattern := b.addConstantValues(input.DType, []int64{1, 1, 1, 2, 1}, []float64{-1, 1})
	if signPattern == nil {
		return nil
	}
	sinSigned := b.Mul(sinBroadcast, signPattern)
	if sinSigned == nil {
		return nil
	}
	rotated := b.Add(b.Mul(stacked, cosBroadcast), b.Mul(swapped, sinSigned))
	if rotated == nil {
		return nil
	}
	return b.Reshape(rotated, []int64{batch, heads, length, headDim})
}

// expandKVHeads mengulang setiap KV head sebanyak group kali berurutan
// (semantik repeat-interleave eager) agar dapat dipasangkan dengan
// query heads: reshape [B,kv,1,T,D] dikali konstanta satu broadcast
// [1,1,group,1,1], lalu reshape menjadi [B,kv*group,T,D].
func (b *Builder) expandKVHeads(value *compiler.Value, kvHeads, queryHeads int64) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if !b.checkValue(value, "kv heads") {
		return nil
	}
	if len(value.Shape) != 4 || value.Shape[1] != kvHeads {
		return b.fail(fmt.Errorf("%w: kv heads value shape %v, want rank 4 with %d heads", errs.ErrInvalidShape, value.Shape, kvHeads))
	}
	if kvHeads == queryHeads {
		return value
	}
	group := queryHeads / kvHeads
	reshaped := b.Reshape(value, []int64{value.Shape[0], kvHeads, 1, value.Shape[2], value.Shape[3]})
	if reshaped == nil {
		return nil
	}
	ones := make([]float64, group)
	for i := range ones {
		ones[i] = 1
	}
	broadcast := b.addConstantValues(value.DType, []int64{1, 1, group, 1, 1}, ones)
	if broadcast == nil {
		return nil
	}
	expanded := b.Mul(reshaped, broadcast)
	if expanded == nil {
		return nil
	}
	return b.Reshape(expanded, []int64{value.Shape[0], queryHeads, value.Shape[2], value.Shape[3]})
}

// MultiHeadAttention menurunkan *transformer.MultiHeadAttention dengan
// semantik eager yang sama: proyeksi q/k/v (Linear tanpa bias), reshape
// dan transpose per head, skor = (Q·Kᵀ)/sqrt(headDim) + masker aditif
// (-Inf terlarang, sama seperti attentionMask eager), softmax sumbu
// terakhir, lalu proyeksi output. hostPaddingMask mengikuti kontrak eager:
// 1 aktif / 0 padding, panjang batch*keyLength.
func (b *Builder) MultiHeadAttention(attn *transformer.MultiHeadAttention, query, key, value *compiler.Value, hostPaddingMask []int64) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if attn == nil {
		return b.fail(fmt.Errorf("%w: nil transformer MultiHeadAttention", errs.ErrInvalidArgument))
	}
	if attn.Rotary != nil {
		return b.fail(fmt.Errorf("%w: RoPE-positioned attention has no lowering through MultiHeadAttention; use DecoderAttention with cosine/sine inputs", errs.ErrUnsupportedOperation))
	}
	if attn.KVHeads != attn.QueryHeads {
		return b.fail(fmt.Errorf("%w: GQA/MQA attention (kvHeads=%d queryHeads=%d) has no lowering through MultiHeadAttention; use DecoderAttention", errs.ErrUnsupportedOperation, attn.KVHeads, attn.QueryHeads))
	}
	return b.multiHeadAttentionCore(attn, query, key, value, hostPaddingMask, nil, nil, nil, false, nil, nil, nil)
}

// DecoderAttention menurunkan self-attention decoder (GQA/MQA + RoPE +
// mask kausal) untuk jalur DecoderLoweringContract: query, key, dan
// value harus nilai graph yang sama; cosine/sine adalah irisan tabel
// untuk token baru yang disediakan pemanggil; paddingMask, bila tidak
// nil, adalah masker aditif invocation-time [batch, 1, seq, kv] dengan
// dtype yang sama seperti query. Baris yang seluruh kuncinya ter-mask
// tidak dapat diperiksa saat lowering pada jalur masker graph dan
// akan menghasilkan NaN softmax saat runtime; pemanggil bertanggung
// jawab atas masker tersebut.
func (b *Builder) DecoderAttention(attn *transformer.MultiHeadAttention, query, key, value *compiler.Value, paddingMask, cosine, sine *compiler.Value) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if attn == nil {
		return b.fail(fmt.Errorf("%w: nil transformer MultiHeadAttention", errs.ErrInvalidArgument))
	}
	if query == nil || key == nil || value == nil || cosine == nil || sine == nil {
		return b.fail(fmt.Errorf("%w: decoder attention requires query/key/value/cosine/sine graph values", errs.ErrInvalidArgument))
	}
	if query != key || key != value {
		return b.fail(fmt.Errorf("%w: decoder attention lowering supports self-attention only in this revision", errs.ErrUnsupportedOperation))
	}
	if attn.Rotary == nil {
		return b.fail(fmt.Errorf("%w: decoder attention requires RoPE-positioned attention", errs.ErrUnsupportedOperation))
	}
	return b.multiHeadAttentionCore(attn, query, key, value, nil, paddingMask, cosine, sine, true, nil, nil, nil)
}

// kvAttentionOutputs menampung nilai key/value lengkap (layout
// KV-head sebelum ekspansi GQA) yang dihasilkan inti attention pada
// mode KV. Nilai-nilai ini adalah output graph yang dimaksudkan
// pemanggil untuk disimpan sebagai cache langkah berikutnya.
type kvAttentionOutputs struct {
	Key   *compiler.Value
	Value *compiler.Value
}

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
		if len(hostPaddingMask) > 0 || graphMask != nil {
			return b.fail(fmt.Errorf("%w: padding masks are not supported with KV-cache attention lowering", errs.ErrUnsupportedOperation))
		}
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
		if !b.checkValue(graphMask, "decoder attention padding mask") {
			return nil
		}
		wantMaskShape := []int64{batch, 1, queryLength, keyLength}
		if graphMask.DType != query.DType || !equalInt64Slices(graphMask.Shape, wantMaskShape) {
			return b.fail(fmt.Errorf("%w: decoder padding mask shape/dtype %v/%s, want %v/%s", errs.ErrInvalidShape, graphMask.Shape, graphMask.DType, wantMaskShape, query.DType))
		}
		if attn.Causal {
			causalValues := make([]float64, int(queryLength*keyLength))
			for queryIndex := int64(0); queryIndex < queryLength; queryIndex++ {
				for keyIndex := int64(0); keyIndex < keyLength; keyIndex++ {
					if keyIndex > queryIndex {
						causalValues[(queryIndex)*keyLength+keyIndex] = math.Inf(-1)
					}
				}
			}
			// Masker kausal per batch identik; broadcast dari satu batch
			// menutupi semua batch melalui aturan broadcast elementwise.
			causalMask := b.addConstantValues(query.DType, []int64{1, 1, queryLength, keyLength}, causalValues[:int(queryLength*keyLength)])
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
	} else if attn.Causal || len(hostPaddingMask) > 0 {
		maskValues := make([]float64, int(batch*queryLength*keyLength))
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

// LearnedPosition menurunkan *transformer.LearnedPositionEmbedding
// sebagai penambahan irisan tabel posisi [1, length, dim] ke input,
// persis semantik gather-per-posisi eager untuk bentuk statis yang
// diberikan. Embedding token (gather oleh indeks token) tidak memiliki
// lowering karena tidak ada operasi gather di compiler IR.
func (b *Builder) LearnedPosition(e *transformer.LearnedPositionEmbedding, input *compiler.Value) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if e == nil || e.Weight == nil {
		return b.fail(fmt.Errorf("%w: nil transformer LearnedPositionEmbedding or weight", errs.ErrInvalidArgument))
	}
	if !b.checkValue(input, "learned position input") {
		return nil
	}
	if len(input.Shape) != 3 || input.Shape[2] != e.Dim {
		return b.fail(fmt.Errorf("%w: learned position input %v, want [batch, time, %d]", errs.ErrInvalidShape, input.Shape, e.Dim))
	}
	length := input.Shape[1]
	if length <= 0 || length > e.MaxLength {
		return b.fail(fmt.Errorf("%w: sequence length %d outside (0, %d]", errs.ErrInvalidShape, length, e.MaxLength))
	}
	if input.DType != dtype.Float32 && input.DType != dtype.Float64 {
		return b.fail(fmt.Errorf("%w: learned position input dtype %s, supported float32/float64 only", errs.ErrUnsupportedDType, input.DType))
	}
	dt, shape, values, err := snapshotParameterValues(e.Weight)
	if err != nil {
		return b.fail(err)
	}
	if len(shape) != 2 || shape[0] != e.MaxLength || shape[1] != e.Dim {
		return b.fail(fmt.Errorf("%w: learned position table shape %v, want [%d, %d]", errs.ErrInvalidShape, shape, e.MaxLength, e.Dim))
	}
	if dt != input.DType {
		return b.fail(fmt.Errorf("%w: learned position table dtype %s != input %s (no implicit promotion)", errs.ErrUnsupportedDType, dt, input.DType))
	}
	count := length * e.Dim
	if count < 0 || count > int64(len(values)) {
		return b.fail(fmt.Errorf("%w: learned position table too small for length %d", errs.ErrInvalidShape, length))
	}
	table := b.addConstantValues(dt, []int64{1, length, e.Dim}, values[:int(count)])
	if table == nil {
		return nil
	}
	return b.Add(input, table)
}

// EncoderBlock menurunkan satu *transformer.EncoderBlock utuh dengan
// urutan eager yang sama: self-attention, residual, Norm1, feed-forward,
// residual, Norm2. Feed-forward GELU exact dan attention RoPE/GQA
// ditolak oleh lowering komponennya masing-masing.
func (b *Builder) EncoderBlock(block *transformer.EncoderBlock, input *compiler.Value, hostPaddingMask []int64) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if block == nil || block.Attention == nil || block.Norm1 == nil || block.Norm2 == nil {
		return b.fail(fmt.Errorf("%w: nil transformer EncoderBlock or components", errs.ErrInvalidArgument))
	}
	attended := b.MultiHeadAttention(block.Attention, input, input, input, hostPaddingMask)
	if attended == nil {
		return nil
	}
	residual := b.Add(input, attended)
	if residual == nil {
		return nil
	}
	normalized := b.Norm(block.Norm1, residual)
	if normalized == nil {
		return nil
	}
	var projected *compiler.Value
	switch ff := block.FeedForwardModule().(type) {
	case *transformer.FeedForward:
		projected = b.FeedForward(ff, normalized)
	case *transformer.SwiGLU:
		projected = b.SwiGLU(ff, normalized)
	default:
		return b.fail(fmt.Errorf("%w: encoder feed-forward module type %T has no nncompile lowering", errs.ErrUnsupportedOperation, ff))
	}
	if projected == nil {
		return nil
	}
	residual = b.Add(residual, projected)
	if residual == nil {
		return nil
	}
	return b.Norm(block.Norm2, residual)
}
