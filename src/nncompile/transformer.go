// Lowering transformer (T29.3): satu blok terpilih, EncoderBlock,
// diturunkan utuh beserta komponen yang menyusunnya. Blok dekoder,
// model penuh (embedding token, tumpukan blok, LM head), RoPE, dan
// GQA/MQA secara eksplisit TIDAK didukung tahap ini — lihat matriks di
// SupportedOps dan bukti pada TASK_29.md.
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

// MultiHeadAttention menurunkan *transformer.MultiHeadAttention dengan
// semantik eager yang sama: proyeksi q/k/v (Linear tanpa bias), reshape
// dan transpose per head, skor = (Q·Kᵀ)/sqrt(headDim) + masker aditif
// (-Inf terlarang, sama seperti attentionMask eager), softmax sumbu
// terakhir, lalu proyeksi output. paddingMask mengikuti kontrak eager:
// 1 aktif / 0 padding, panjang batch*keyLength.
func (b *Builder) MultiHeadAttention(attn *transformer.MultiHeadAttention, query, key, value *compiler.Value, paddingMask []int64) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if attn == nil {
		return b.fail(fmt.Errorf("%w: nil transformer MultiHeadAttention", errs.ErrInvalidArgument))
	}
	if attn.Rotary != nil {
		return b.fail(fmt.Errorf("%w: RoPE-positioned attention has no nncompile lowering (no slice/rotate operation in compiler IR)", errs.ErrUnsupportedOperation))
	}
	if attn.KVHeads != attn.QueryHeads {
		return b.fail(fmt.Errorf("%w: GQA/MQA attention (kvHeads=%d queryHeads=%d) has no nncompile lowering (no repeat-head operation in compiler IR)", errs.ErrUnsupportedOperation, attn.KVHeads, attn.QueryHeads))
	}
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
	batch, queryLength, keyLength := query.Shape[0], query.Shape[1], key.Shape[1]
	if key.Shape[0] != batch || value.Shape[0] != batch || value.Shape[1] != keyLength {
		return b.fail(fmt.Errorf("%w: attention shapes query=%v key=%v value=%v batch/key-length mismatch", errs.ErrInvalidShape, query.Shape, key.Shape, value.Shape))
	}
	if query.DType != key.DType || key.DType != value.DType {
		return b.fail(fmt.Errorf("%w: attention dtypes %s/%s/%s must match", errs.ErrUnsupportedDType, query.DType, key.DType, value.DType))
	}
	if len(paddingMask) > 0 {
		if int64(len(paddingMask)) != batch*keyLength {
			return b.fail(fmt.Errorf("%w: padding mask has %d values, want %d", errs.ErrInvalidShape, len(paddingMask), batch*keyLength))
		}
	}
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
				if len(paddingMask) > 0 && paddingMask[batchIndex*keyLength+keyIndex] == 0 {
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
	keyHeads := project(keyProj, key, keyLength, attn.KVHeads)
	if keyHeads == nil {
		return nil
	}
	valueHeads := project(valueProj, value, keyLength, attn.KVHeads)
	if valueHeads == nil {
		return nil
	}

	transposedKeys := b.Transpose(keyHeads, []int{0, 1, 3, 2})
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

	if attn.Causal || len(paddingMask) > 0 {
		maskValues := make([]float64, int(batch*queryLength*keyLength))
		for batchIndex := int64(0); batchIndex < batch; batchIndex++ {
			for queryIndex := int64(0); queryIndex < queryLength; queryIndex++ {
				for keyIndex := int64(0); keyIndex < keyLength; keyIndex++ {
					allowed := true
					if len(paddingMask) > 0 && paddingMask[batchIndex*keyLength+keyIndex] == 0 {
						allowed = false
					}
					if attn.Causal && keyIndex > queryIndex {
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
	attended := b.MatMul(probabilities, valueHeads)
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
func (b *Builder) EncoderBlock(block *transformer.EncoderBlock, input *compiler.Value, paddingMask []int64) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if block == nil || block.Attention == nil || block.Norm1 == nil || block.Norm2 == nil {
		return b.fail(fmt.Errorf("%w: nil transformer EncoderBlock or components", errs.ErrInvalidArgument))
	}
	attended := b.MultiHeadAttention(block.Attention, input, input, input, paddingMask)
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
