// Lowering transformer (T29.3, diperluas T33.2/T33.3): EncoderBlock
// terpilih, blok dekoder kausal, dan model decoder-only penuh
// diturunkan beserta komponennya (termasuk RoPE dan GQA/MQA pada jalur
// dekoder serta langkah KV inkremental). Lihat matriks di SupportedOps
// dan bukti pada TASK_29.md/TASK_33.md.
package nncompile

import (
	"fmt"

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
