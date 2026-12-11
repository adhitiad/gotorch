package nncompile

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// meanLast merekam mean atas sumbu terakhir dengan keepDims, dipakai
// komposisi normalisasi. Rank input harus diketahui (>= 1).
func (b *Builder) meanLast(a *compiler.Value) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if !b.checkValue(a, "mean input") {
		return nil
	}
	rank := len(a.Shape)
	if rank == 0 {
		return b.fail(fmt.Errorf("%w: mean over last axis requires rank >= 1 input", errs.ErrInvalidShape))
	}
	return b.applyAttrs(compiler.OpMeanAxes, compiler.NodeAttrs{
		compiler.AttrAxes:     []int{rank - 1},
		compiler.AttrKeepDims: true,
	}, a)
}

func (b *Builder) normInput(layerName string, input *compiler.Value) bool {
	if !b.ready() {
		return false
	}
	if !b.checkValue(input, layerName+" input") {
		return false
	}
	if len(input.Shape) == 0 {
		b.fail(fmt.Errorf("%w: %s requires rank >= 1 input", errs.ErrInvalidShape, layerName))
		return false
	}
	if input.DType != dtype.Float32 && input.DType != dtype.Float64 {
		b.fail(fmt.Errorf("%w: %s input dtype %s, supported float32/float64 only", errs.ErrUnsupportedDType, layerName, input.DType))
		return false
	}
	return true
}

func (b *Builder) normFeatures(layerName string, param *compiler.Value, input *compiler.Value) bool {
	if len(param.Shape) != 1 {
		b.fail(fmt.Errorf("%w: %s parameter rank %d, want rank 1", errs.ErrInvalidShape, layerName, len(param.Shape)))
		return false
	}
	if input.Shape[len(input.Shape)-1] != param.Shape[0] {
		b.fail(fmt.Errorf("%w: %s last dim %d != features %d", errs.ErrInvalidShape, layerName, input.Shape[len(input.Shape)-1], param.Shape[0]))
		return false
	}
	return true
}

// LayerNorm menurunkan *nn.LayerNorm secara komposisional mengikuti
// rumus eager nn.layerNormData: mean/var (biased) atas sumbu terakhir,
// normalized = (x-mean)/sqrt(var+eps), out = gamma*normalized+beta.
// Gamma/beta adalah konstanta graph snapshot parameter.
func (b *Builder) LayerNorm(layer *nn.LayerNorm, input *compiler.Value) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if layer == nil || layer.Gamma == nil || layer.Beta == nil {
		return b.fail(fmt.Errorf("%w: nil nn.LayerNorm or parameters", errs.ErrInvalidArgument))
	}
	if layer.Epsilon <= 0 {
		return b.fail(fmt.Errorf("%w: nn.LayerNorm epsilon %g must be positive", errs.ErrInvalidArgument, layer.Epsilon))
	}
	if !b.normInput("layernorm", input) {
		return nil
	}
	gamma := b.ConstantParameter(layer.Gamma)
	if gamma == nil {
		return nil
	}
	if !b.normFeatures("layernorm", gamma, input) {
		return nil
	}
	beta := b.ConstantParameter(layer.Beta)
	if beta == nil {
		return nil
	}
	if !b.normFeatures("layernorm", beta, input) {
		return nil
	}
	mean := b.meanLast(input)
	if mean == nil {
		return nil
	}
	centered := b.Sub(input, mean)
	if centered == nil {
		return nil
	}
	squared := b.Mul(centered, centered)
	if squared == nil {
		return nil
	}
	variance := b.meanLast(squared)
	if variance == nil {
		return nil
	}
	epsilon := b.scalarConstant(input.DType, layer.Epsilon)
	if epsilon == nil {
		return nil
	}
	denominator := b.Sqrt(b.Add(variance, epsilon))
	if denominator == nil {
		return nil
	}
	normalized := b.Div(centered, denominator)
	if normalized == nil {
		return nil
	}
	scaled := b.Mul(gamma, normalized)
	if scaled == nil {
		return nil
	}
	return b.Add(scaled, beta)
}

// RMSNorm menurunkan *nn.RMSNorm secara komposisional mengikuti rumus
// eager nn.rmsNormData: out = (gamma*x) / sqrt(mean(x^2)+eps), dengan
// asosiasi yang sama seperti eager.
func (b *Builder) RMSNorm(layer *nn.RMSNorm, input *compiler.Value) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if layer == nil || layer.Gamma == nil {
		return b.fail(fmt.Errorf("%w: nil nn.RMSNorm or gamma", errs.ErrInvalidArgument))
	}
	if layer.Epsilon <= 0 {
		return b.fail(fmt.Errorf("%w: nn.RMSNorm epsilon %g must be positive", errs.ErrInvalidArgument, layer.Epsilon))
	}
	if !b.normInput("rmsnorm", input) {
		return nil
	}
	gamma := b.ConstantParameter(layer.Gamma)
	if gamma == nil {
		return nil
	}
	if !b.normFeatures("rmsnorm", gamma, input) {
		return nil
	}
	squared := b.Mul(input, input)
	if squared == nil {
		return nil
	}
	meanSquare := b.meanLast(squared)
	if meanSquare == nil {
		return nil
	}
	epsilon := b.scalarConstant(input.DType, layer.Epsilon)
	if epsilon == nil {
		return nil
	}
	denominator := b.Sqrt(b.Add(meanSquare, epsilon))
	if denominator == nil {
		return nil
	}
	one := b.scalarConstant(input.DType, 1)
	if one == nil {
		return nil
	}
	inverse := b.Div(one, denominator)
	if inverse == nil {
		return nil
	}
	scaled := b.Mul(gamma, input)
	if scaled == nil {
		return nil
	}
	return b.Mul(scaled, inverse)
}

// BiasAdd menurunkan penambahan bias rank-1 pada baris terakhir input
// rank-2, setara nn.BiasAdd.
func (b *Builder) BiasAdd(input, bias *compiler.Value) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if !b.checkValue(input, "biasadd input") || !b.checkValue(bias, "biasadd bias") {
		return nil
	}
	return b.Add(input, bias)
}

// Build memvalidasi dan menginferensikan graph, lalu mengembalikannya.
// Sedikitnya satu Output wajib direkam (seperti Capture).
func (b *Builder) Build() (*compiler.Graph, error) {
	if b == nil || b.graph == nil {
		return nil, fmt.Errorf("%w: nil builder", errs.ErrInvalidArgument)
	}
	if b.err != nil {
		return nil, b.err
	}
	if len(b.outputs) == 0 {
		return nil, fmt.Errorf("%w: nncompile graph %q recorded no outputs", errs.ErrInvalidArgument, b.graph.Name())
	}
	if err := compiler.AssignInferredOutputs(b.graph); err != nil {
		return nil, fmt.Errorf("%w: build %q: %w", errs.ErrInvalidArgument, b.graph.Name(), err)
	}
	return b.graph, nil
}

// SeedParameterInputs membuat peta input graph dari nilai parameter
// saat ini untuk value yang ditandai ParameterInput (atau placeholder
// apa pun yang disediakan pemanggil lewat mapping). Kepemilikan:
// tensor di dalam peta adalah pinjaman (borrowed) dari parameter —
// handle yang sama persis dengan param.Value() — sehingga pemanggil
// TIDAK boleh menutupnya dan engine tidak pernah menutup input
// pemanggil; parameter tetap dimiliki modul pemiliknya dan hanya
// pemilik itulah yang menutupnya. Setiap panggilan meminjam nilai
// parameter saat ini, sehingga mutasi parameter antar-eksekusi
// teramati oleh eksekusi berikutnya pada graph yang sama.
func SeedParameterInputs(graph *compiler.Graph, params map[compiler.ValueID]*nn.Parameter) (map[compiler.ValueID]any, error) {
	if graph == nil {
		return nil, fmt.Errorf("%w: nil graph", errs.ErrInvalidArgument)
	}
	out := make(map[compiler.ValueID]any, len(params))
	for id, param := range params {
		if param == nil {
			return nil, fmt.Errorf("%w: nil parameter for value %d", errs.ErrInvalidArgument, id)
		}
		value := param.Value()
		if value == nil {
			return nil, fmt.Errorf("%w: parameter %q is closed", errs.ErrInvalidState, param.Name())
		}
		out[id] = value
	}
	return out, nil
}

// SupportedOps mengembalikan daftar nama operasi nn yang dapat
// diturunkan builder ini, untuk dokumentasi dan pemeriksaan pemanggil.
func SupportedOps() []string {
	return []string{
		"nn.Linear (via transpose+matmul[+add])",
		"nn.Conv2D (via conv2d[+reshape+add])",
		"nn.Activation:relu/sigmoid/tanh (direct IR ops)",
		"nn.Activation:silu (x*sigmoid(x))",
		"nn.Activation:gelu_tanh (composed tanh formula)",
		"nn.Dropout (eval mode or probability 0: identity)",
		"nn.LayerNorm (composed mean/var/sqrt/div)",
		"nn.RMSNorm (composed mean-square/sqrt/div)",
		"transformer.MultiHeadAttention (MHA only, no RoPE, causal/padding mask)",
		"transformer.FeedForward (gelu_tanh only) / SwiGLU",
		"transformer.EncoderBlock (selected block)",
		"transformer.CausalDecoderBlock / DecoderOnlyModel (full-forward specialization via DecoderLoweringContract; GQA+RoPE included)",
		"transformer.CausalDecoderBlockWithKV / DecoderModelWithKV + CompiledDecoderSession (incremental KV steps; transactional transformer.KVState reuse; decoder parameters seeded per run, never snapshotted as graph constants; default pipeline optimization opt-in via DecoderSessionOptions.Optimize)",
		"compiler gather (token embedding row lookup via Gather; int64 indices)",
		"compiler concat (two-input join along axis via Concat; KV materialization)",
		"transformer.LearnedPositionEmbedding (table slice + add)",
		"nn.BiasAdd (via add)",
		"nn.Softmax",
		"nn.Reshape/Transpose/MatMul/Sub/Div/Sqrt (functional, via IR ops)",
	}
}
