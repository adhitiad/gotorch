package nncompile

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// Softmax merekam softmax atas sumbu terakhir (kontrak nn.Softmax).
// Axis dinyatakan eksplisit sebagai -1 dinormalisasi ke rank-1 tidak
// tersedia saat lowering karena rank input diketahui dari value input:
// axis diturunkan dari rank input pada waktu lowering.
func (b *Builder) Softmax(a *compiler.Value) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if !b.checkValue(a, "softmax input") {
		return nil
	}
	rank := len(a.Shape)
	if rank == 0 {
		return b.fail(fmt.Errorf("%w: softmax requires rank >= 1 input", errs.ErrInvalidArgument))
	}
	node := b.applyAttrs(compiler.OpSoftmax, compiler.NodeAttrs{
		compiler.AttrAxis: rank - 1,
	}, a)
	return node
}

// Gather merekam lookup baris embedding: table [vocab, dim] float32/
// float64 dan indices int64 berbentuk apa pun menghasilkan tensor
// berbentuk indices.shape ++ [dim]. Indeks di luar rentang gagal saat
// eksekusi dengan ErrOutOfBounds sebelum output dialokasikan.
func (b *Builder) Gather(table, indices *compiler.Value) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if !b.checkValue(table, "gather table") || !b.checkValue(indices, "gather indices") {
		return nil
	}
	return b.apply(compiler.OpGather, table, indices)
}

// Concat merekam penggabungan dua tensor di sepanjang axis (attr axis
// wajib, negatif dihitung dari akhir): dtype dan semua dimensi selain
// axis harus sama, dimensi axis dijumlahkan. Dipakai lowering KV untuk
// mematerialisasi tensor key/value kontigu [cached, baru] di dalam
// graph; itu bukan kernel paged-attention.
func (b *Builder) Concat(a, c *compiler.Value, axis int) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if !b.checkValue(a, "concat input 0") || !b.checkValue(c, "concat input 1") {
		return nil
	}
	return b.applyAttrs(compiler.OpConcat, compiler.NodeAttrs{compiler.AttrAxis: axis}, a, c)
}

func (b *Builder) applyAttrs(op compiler.OpType, attrs compiler.NodeAttrs, inputs ...*compiler.Value) *compiler.Value {
	if !b.ready() {
		return nil
	}
	for i, in := range inputs {
		if !b.checkValue(in, fmt.Sprintf("op %s input %d", op, i)) {
			return nil
		}
	}
	node, err := b.graph.AddNodeWithAttrs(op, attrs, inputs...)
	if err != nil {
		return b.fail(err)
	}
	out := b.inferNode(node)
	if out == nil {
		return nil
	}
	if op == compiler.OpOutput {
		b.outputs = append(b.outputs, node.Outputs[0].ID)
	}
	return out
}

// Output menandai v sebagai output graph.
func (b *Builder) Output(v *compiler.Value) *compiler.Value {
	return b.apply(compiler.OpOutput, v)
}

// Linear menurunkan *nn.Linear menjadi transpose(weight) (konstanta
// graph), matmul, dan add bias opsional. Input harus rank-2 [batch, in]
// persis seperti kontrak eager Linear.
func (b *Builder) Linear(layer *nn.Linear, input *compiler.Value) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if layer == nil || layer.WeightParameter() == nil {
		return b.fail(fmt.Errorf("%w: nil nn.Linear or weight", errs.ErrInvalidArgument))
	}
	if !b.checkValue(input, "linear input") {
		return nil
	}
	if len(input.Shape) != 2 {
		return b.fail(fmt.Errorf("%w: linear input rank %d, want rank 2", errs.ErrInvalidShape, len(input.Shape)))
	}
	if input.DType != dtype.Float32 && input.DType != dtype.Float64 {
		return b.fail(fmt.Errorf("%w: linear input dtype %s, supported float32/float64 only", errs.ErrUnsupportedDType, input.DType))
	}
	weight := b.ConstantParameter(layer.WeightParameter())
	if weight == nil {
		return nil
	}
	// Transpose weight [out,in] -> [in,out] sebagai node transpose.
	transposed := b.applyAttrs(compiler.OpTranspose, compiler.NodeAttrs{
		compiler.AttrPerm: []int{1, 0},
	}, weight)
	if transposed == nil {
		return nil
	}
	projected := b.MatMul(input, transposed)
	if projected == nil {
		return nil
	}
	if layer.Bias == nil {
		return projected
	}
	bias := b.ConstantParameter(layer.Bias)
	if bias == nil {
		return nil
	}
	return b.Add(projected, bias)
}

// Conv2D menurunkan *nn.Conv2D menjadi node conv2d IR (input × weight
// NCHW) dengan attr stride/padding simetris [s,s]/[p,p], dilation [1,1],
// groups 1 — persis semantik eager nn.Conv2D, yang tidak memiliki
// dilation/groups. Bila bias ada, bias rank-1 [out] direshape menjadi
// [1,out,1,1] dan ditambahkan mengikuti broadcast IR.
func (b *Builder) Conv2D(layer *nn.Conv2D, input *compiler.Value) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if layer == nil || layer.Weight == nil {
		return b.fail(fmt.Errorf("%w: nil nn.Conv2D or weight", errs.ErrInvalidArgument))
	}
	if !b.checkValue(input, "conv2d input") {
		return nil
	}
	if len(input.Shape) != 4 {
		return b.fail(fmt.Errorf("%w: conv2d input rank %d, want rank 4 (NCHW)", errs.ErrInvalidShape, len(input.Shape)))
	}
	if input.DType != dtype.Float32 && input.DType != dtype.Float64 {
		return b.fail(fmt.Errorf("%w: conv2d input dtype %s, supported float32/float64 only", errs.ErrUnsupportedDType, input.DType))
	}
	if layer.Stride < 1 || layer.Padding < 0 {
		return b.fail(fmt.Errorf("%w: conv2d stride/padding %d/%d invalid", errs.ErrInvalidShape, layer.Stride, layer.Padding))
	}
	weight := b.ConstantParameter(layer.Weight)
	if weight == nil {
		return nil
	}
	if len(weight.Shape) != 4 {
		return b.fail(fmt.Errorf("%w: conv2d weight rank %d, want rank 4 (OIHW)", errs.ErrInvalidShape, len(weight.Shape)))
	}
	if input.Shape[1] != weight.Shape[1] {
		return b.fail(fmt.Errorf("%w: conv2d input channels %d != weight channels %d", errs.ErrInvalidShape, input.Shape[1], weight.Shape[1]))
	}
	s := int(layer.Stride)
	p := int(layer.Padding)
	conv := b.applyAttrs(compiler.OpConv2D, compiler.NodeAttrs{
		compiler.AttrStride:   []int{s, s},
		compiler.AttrPadding:  []int{p, p},
		compiler.AttrDilation: []int{1, 1},
		compiler.AttrGroups:   1,
	}, input, weight)
	if conv == nil {
		return nil
	}
	if layer.Bias == nil {
		return conv
	}
	bias := b.ConstantParameter(layer.Bias)
	if bias == nil {
		return nil
	}
	if len(bias.Shape) != 1 || bias.Shape[0] != weight.Shape[0] {
		return b.fail(fmt.Errorf("%w: conv2d bias shape %v, want [%d]", errs.ErrInvalidShape, bias.Shape, weight.Shape[0]))
	}
	reshaped := b.Reshape(bias, []int64{1, weight.Shape[0], 1, 1})
	if reshaped == nil {
		return nil
	}
	return b.Add(conv, reshaped)
}

// addConstantValues membuat konstanta graph dari nilai float64 mentah
// dengan shape eksplisit. Nilai disalin defensif oleh SetConstantValue
// sesuai kontrak tabel konstanta.
func (b *Builder) addConstantValues(dt dtype.DType, shape []int64, values []float64) *compiler.Value {
	if !b.ready() {
		return nil
	}
	node, err := b.graph.AddNode(compiler.OpConstant)
	if err != nil {
		return b.fail(err)
	}
	out := node.Outputs[0]
	out.DType = dt
	out.Shape = make([]int64, len(shape))
	copy(out.Shape, shape)
	if err := b.graph.SetConstantValue(out.ID, values); err != nil {
		return b.fail(err)
	}
	return out
}

// scalarConstant membuat konstanta graph rank-1 berisi satu nilai untuk
// komposisi aktivasi. Konstanta dibroadcast oleh inferensi elementwise IR.
func (b *Builder) scalarConstant(dt dtype.DType, value float64) *compiler.Value {
	return b.addConstantValues(dt, []int64{1}, []float64{value})
}

const (
	geluTanhScale       = 0.7978845608028654
	geluTanhCoefficient = 0.044715
	geluTanhHalf        = 0.5
)

// geluTanh menurunkan GELU aproksimasi tanh secara komposisional dengan
// urutan operasi yang sama dengan nn.geluTanhForward:
// 0.5*x*(1+tanh(scale*(0.044715*x^3 + x))).
func (b *Builder) geluTanh(input *compiler.Value) *compiler.Value {
	dt := input.DType
	if dt != dtype.Float32 && dt != dtype.Float64 {
		return b.fail(fmt.Errorf("%w: gelu_tanh input dtype %s, supported float32/float64 only", errs.ErrUnsupportedDType, dt))
	}
	// Konstanta skalar komposisi berbentuk [1] dan dibroadcast mengikuti
	// aturan elementwise IR; input rank-0 akan menghasilkan output rank-1
	// yang salah bentuk, jadi ditolak eksplisit.
	if len(input.Shape) == 0 {
		return b.fail(fmt.Errorf("%w: gelu_tanh requires rank >= 1 input", errs.ErrInvalidShape))
	}
	x2 := b.Mul(input, input)
	if x2 == nil {
		return nil
	}
	x3 := b.Mul(x2, input)
	if x3 == nil {
		return nil
	}
	coef := b.scalarConstant(dt, geluTanhCoefficient)
	if coef == nil {
		return nil
	}
	cubicTerm := b.Mul(coef, x3)
	if cubicTerm == nil {
		return nil
	}
	cubic := b.Add(cubicTerm, input)
	if cubic == nil {
		return nil
	}
	scale := b.scalarConstant(dt, geluTanhScale)
	if scale == nil {
		return nil
	}
	scaled := b.Mul(scale, cubic)
	if scaled == nil {
		return nil
	}
	tangent := b.Tanh(scaled)
	if tangent == nil {
		return nil
	}
	one := b.scalarConstant(dt, 1)
	if one == nil {
		return nil
	}
	onePlus := b.Add(one, tangent)
	if onePlus == nil {
		return nil
	}
	half := b.scalarConstant(dt, geluTanhHalf)
	if half == nil {
		return nil
	}
	halfX := b.Mul(half, input)
	if halfX == nil {
		return nil
	}
	return b.Mul(halfX, onePlus)
}

// silu menurunkan SiLU secara komposisional: x * sigmoid(x), sama dengan
// nn.siluForward.
func (b *Builder) silu(input *compiler.Value) *compiler.Value {
	s := b.Sigmoid(input)
	if s == nil {
		return nil
	}
	return b.Mul(input, s)
}

// Activation menurunkan *nn.Activation yang op-nya memiliki padanan IR
// terdaftar atau komposisi eksak dari op terdaftar: ReLU, Sigmoid, dan
// Tanh sebagai node langsung; SiLU sebagai x*sigmoid(x); GELU-tanh
// sebagai komposisi tanh sesuai rumus nn. GELU exact (erf) tidak
// memiliki kernel IR dan ditolak eksplisit dengan
// ErrUnsupportedOperation; tidak pernah didekati diam-diam.
func (b *Builder) Activation(layer *nn.Activation, input *compiler.Value) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if layer == nil {
		return b.fail(fmt.Errorf("%w: nil nn.Activation", errs.ErrInvalidArgument))
	}
	if !b.checkValue(input, "activation input") {
		return nil
	}
	switch layer.OpName() {
	case nn.OpReLU:
		return b.Relu(input)
	case nn.OpSigmoid:
		return b.Sigmoid(input)
	case nn.OpTanh:
		return b.Tanh(input)
	case nn.OpGELUTanh:
		return b.geluTanh(input)
	case nn.OpSiLU:
		return b.silu(input)
	default:
		return b.fail(fmt.Errorf("%w: nn activation %q has no compiler lowering", errs.ErrUnsupportedOperation, layer.OpName()))
	}
}

// Dropout menurunkan *nn.Dropout hanya untuk semantik yang deterministik
// pada graph statis: mode eval, atau probabilitas 0, keduanya identitas
// persis seperti forward eager. Dropout mode latih dengan probabilitas
// > 0 menggambar masker RNG baru pada setiap forward eager, yang tidak
// dapat direplikasi graph statis tanpa menyamarkan masker beku sebagai
// dropout, sehingga ditolak eksplisit dengan ErrUnsupportedOperation.
func (b *Builder) Dropout(layer *nn.Dropout, input *compiler.Value) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if layer == nil {
		return b.fail(fmt.Errorf("%w: nil nn.Dropout", errs.ErrInvalidArgument))
	}
	if !b.checkValue(input, "dropout input") {
		return nil
	}
	if math.IsNaN(layer.Probability) || layer.Probability < 0 || layer.Probability >= 1 {
		return b.fail(fmt.Errorf("%w: dropout probability %g outside [0,1)", errs.ErrInvalidArgument, layer.Probability))
	}
	if layer.Probability > 0 && layer.IsTraining() {
		return b.fail(fmt.Errorf("%w: training-mode nn.Dropout with probability %g draws a fresh mask per forward and has no static-graph lowering; use eval mode", errs.ErrUnsupportedOperation, layer.Probability))
	}
	return input
}
