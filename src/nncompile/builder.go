// Package nncompile menurunkan himpunan terpilih dan eksplisit dari
// operasi nn (eager, di atas autograd Tape) menjadi graph IR compiler
// yang dapat dieksekusi oleh jalur compiler yang sudah ada. Paket ini
// adalah batas lowering TASK_29: ia tidak menangkap eksekusi eager secara
// otomatis dan tidak mengimplikasikan dukungan di luar matriks yang
// dinyatakan di sini.
//
// Kontrak lowering (T29.1):
//   - Hanya forward inference yang diturunkan. Tidak ada backward/training
//     graph dan tidak ada integrasi compiler-autograd.
//   - Hanya float32/float64 yang diterima; dtype lain ditolak di waktu
//     lowering dengan ErrUnsupportedDType (tidak ada promosi implisit).
//   - Shape statis penuh dari layer eager; dimensi dinamis/negatif tetap
//     ditolak oleh AddValue, dan bentuk hasil inferensi mengikuti aturan
//     broadcast dan matmul compiler yang sama dengan kontrak compute.
//   - Parameter diturunkan sebagai konstanta graph (snapshot nilai eager
//     saat lowering) TANPA mark parameter, sehingga transform tidak
//     menganggapnya dapat dimutasi. Helper SeedParameterInputs menyematkan
//     tensor parameter saat ini sebagai input graph terpisah; keduanya
//     tidak boleh digabung dalam satu graph yang sama.
//   - Conv2D diturunkan menjadi node conv2d IR (stride/padding simetris,
//     dilation [1,1], groups 1) plus, bila bias ada, reshape bias
//     [out] -> [1,out,1,1] dan add. Dropout hanya diturunkan sebagai
//     identitas pada mode eval atau probabilitas 0; dropout mode latih
//     dengan probabilitas > 0 ditolak karena graph statis tidak dapat
//     menggambar masker baru per forward.
//   - Operasi yang tidak ada di matriks dukungan gagal di waktu lowering
//     dengan ErrUnsupportedOperation; tidak ada fallback senyap.
package nncompile

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/compiler"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Builder membangun satu graph compiler dari operasi nn yang didukung.
// Nilai yang diterima dan dikembalikan adalah *compiler.Value simbolik;
// Builder harus dibuang setelah Build.
type Builder struct {
	graph     *compiler.Graph
	err       error
	outputs   []compiler.ValueID
	linearUse map[*nn.Linear]bool
	// seededParams memetakan *nn.Parameter yang nilai graph-nya sudah
	// dibuat sebagai ParameterInput seeded (oleh LowerInputs kontrak
	// decoder) ke value tersebut. ConstantParameter mengembalikan
	// value seeded ini alih-alih snapshot konstanta, sehingga graph
	// yang dapat dipakai ulang antar-eksekusi tidak pernah membekukan
	// nilai parameter sebagai konstanta waktu kompilasi (T33.4).
	seededParams map[*nn.Parameter]*compiler.Value
}

// NewBuilder membuat Builder baru atas graph bernama name.
func NewBuilder(name string) *Builder {
	return &Builder{graph: compiler.NewGraph(name), linearUse: make(map[*nn.Linear]bool), seededParams: make(map[*nn.Parameter]*compiler.Value)}
}

// Graph mengembalikan graph yang sedang dibangun (masih dapat diubah
// oleh Builder sebelum Build dipanggil).
func (b *Builder) Graph() *compiler.Graph {
	if b == nil {
		return nil
	}
	return b.graph
}

func (b *Builder) ready() bool {
	if b == nil || b.graph == nil {
		return false
	}
	return b.err == nil
}

func (b *Builder) fail(err error) *compiler.Value {
	if b != nil && b.err == nil {
		b.err = err
	}
	return nil
}

// Input menambahkan nilai input graph eksternal bertipe dengan shape
// statis yang diberikan. Input adalah nilai tanpa produser (From == nil),
// sesuai pola Tracer.Input; layout selalu contiguous.
func (b *Builder) Input(dt dtype.DType, shape []int64) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if dt != dtype.Float32 && dt != dtype.Float64 {
		return b.fail(fmt.Errorf("%w: nncompile input dtype %s, supported float32/float64 only", errs.ErrUnsupportedDType, dt))
	}
	value, err := b.graph.AddValue(dt, shape)
	if err != nil {
		return b.fail(err)
	}
	return value
}

// IndexInput menambahkan input kontrol indeks int64 (mis. token ID
// untuk embedding gather yang diturunkan di tahap berikutnya). Input
// biasa tetap khusus float32/float64 lewat Input; metode ini secara
// eksplisit hanya untuk nilai indeks, dengan shape statis yang sama
// dengan Input. Nilai yang dihasilkan adalah input eksternal tanpa
// produser dan tidak ditandai sebagai parameter.
func (b *Builder) IndexInput(shape []int64) *compiler.Value {
	if !b.ready() {
		return nil
	}
	value, err := b.graph.AddValue(dtype.Int64, shape)
	if err != nil {
		return b.fail(err)
	}
	return value
}

// ParameterInput menambahkan placeholder eksternal yang DITANDAI sebagai
// parameter (MarkParameter). Ini memberikan kepemilikan input pada
// pemanggil: nilai tensor sesungguhnya disematkan per eksekusi lewat
// SeedParameterInputs, bukan dibekukan di graph. Jangan gabungkan dengan
// constant snapshot dari ConstantParameter pada graph yang sama.
func (b *Builder) ParameterInput(dt dtype.DType, shape []int64) *compiler.Value {
	value := b.Input(dt, shape)
	if value == nil || !b.ready() {
		return nil
	}
	if err := b.graph.MarkParameter(value.ID, true); err != nil {
		return b.fail(err)
	}
	return value
}

// registerSeededParameter mencatat bahwa value graph parameter sudah
// dibuat sebagai input seeded oleh pemanggil (LowerInputs). Panggilan
// ConstantParameter berikutnya untuk parameter yang sama mengembalikan
// value seeded tersebut, bukan snapshot konstanta baru.
func (b *Builder) registerSeededParameter(parameter *nn.Parameter, value *compiler.Value) {
	if b == nil || parameter == nil || value == nil {
		return
	}
	if b.seededParams == nil {
		b.seededParams = make(map[*nn.Parameter]*compiler.Value)
	}
	b.seededParams[parameter] = value
}

// ConstantParameter menurunkan parameter nn sebagai konstanta graph:
// snapshot nilai parameter saat ini disalin (defensif) ke tabel konstanta
// graph. Nilai TIDAK ditandai sebagai parameter, sehingga pass/fusion
// memperlakukannya immutable. Snapshot tidak berubah ketika parameter
// eager diperbarui kemudian; turunkan ulang untuk nilai baru.
//
// Pengecualian kontrak decoder (T33.4): bila parameter sudah
// didaftarkan sebagai input seeded lewat registerSeededParameter
// (LowerInputs), fungsi ini mengembalikan value seeded tersebut
// sehingga graph terkompilasi yang dipakai ulang tidak menangkap
// nilai runtime sebagai konstanta waktu kompilasi; dtype/shape value
// seeded harus sama persis dengan parameter dan diperiksa di sini.
func (b *Builder) ConstantParameter(parameter *nn.Parameter) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if parameter == nil {
		return b.fail(fmt.Errorf("%w: nil nn parameter", errs.ErrInvalidArgument))
	}
	if seeded, ok := b.seededParams[parameter]; ok {
		current := parameter.Value()
		if current == nil {
			return b.fail(fmt.Errorf("%w: seeded parameter %q is closed", errs.ErrInvalidState, parameter.Name()))
		}
		meta, err := current.Metadata()
		if err != nil {
			return b.fail(err)
		}
		if seeded.DType != meta.DType() || !equalInt64Slices(seeded.Shape, meta.Shape().Dims()) {
			return b.fail(fmt.Errorf("%w: seeded value for parameter %q has dtype/shape %s/%v, parameter is %s/%v", errs.ErrInvalidArgument, parameter.Name(), seeded.DType, seeded.Shape, meta.DType(), meta.Shape().Dims()))
		}
		return seeded
	}
	dt, shape, values, err := snapshotParameterValues(parameter)
	if err != nil {
		return b.fail(err)
	}
	// Nilai konstanta melekat pada output node konstanta itu sendiri;
	// tidak ada value buatan tambahan agar graph tidak memuat value
	// yatim tanpa produser.
	return b.addConstantValues(dt, shape, values)
}

// snapshotParameterValues menyalin nilai parameter saat ini sebagai
// []float64 beserta dtype/shape-nya, dengan snapshot tensor defensif
// yang ditutup sebelum kembali.
func snapshotParameterValues(parameter *nn.Parameter) (dtype.DType, []int64, []float64, error) {
	snapshot, err := parameter.Snapshot()
	if err != nil {
		return dtype.Invalid, nil, nil, err
	}
	defer snapshot.Close()
	meta, err := snapshot.Metadata()
	if err != nil {
		return dtype.Invalid, nil, nil, err
	}
	dt := meta.DType()
	if dt != dtype.Float32 && dt != dtype.Float64 {
		return dtype.Invalid, nil, nil, fmt.Errorf("%w: parameter %q dtype %s, supported float32/float64 only", errs.ErrUnsupportedDType, parameter.Name(), dt)
	}
	values, err := tensorFloatValues(snapshot)
	if err != nil {
		return dtype.Invalid, nil, nil, err
	}
	return dt, meta.Shape().Dims(), values, nil
}

func tensorFloatValues(t *tensor.Tensor) ([]float64, error) {
	meta, err := t.Metadata()
	if err != nil {
		return nil, err
	}
	switch meta.DType() {
	case dtype.Float32:
		items, err := tensor.Read[float32](t)
		if err != nil {
			return nil, err
		}
		out := make([]float64, len(items))
		for i, item := range items {
			out[i] = float64(item)
		}
		return out, nil
	case dtype.Float64:
		return tensor.Read[float64](t)
	default:
		return nil, fmt.Errorf("%w: expected float32 or float64, got %s", errs.ErrUnsupportedDType, meta.DType())
	}
}

func (b *Builder) checkValue(v *compiler.Value, what string) bool {
	if v == nil {
		b.fail(fmt.Errorf("%w: %s is nil", errs.ErrInvalidArgument, what))
		return false
	}
	registered, ok := b.graph.Value(v.ID)
	if !ok || registered != v {
		b.fail(fmt.Errorf("%w: %s references a value outside this graph", errs.ErrValueNotFound, what))
		return false
	}
	return true
}

// inferNode segera menginfer dan menetapkan metadata output node yang
// baru dibuat. Tanpa ini output node antara tetap berrdtype Invalid dan
// shape nil sampai Build, sehingga lowering berantai (layer yang
// memakan output layer lain) tidak dapat memeriksa dtype/rank/channel
// inputnya — padahal pola berantai adalah pemakaian utama builder.
func (b *Builder) inferNode(node *compiler.Node) *compiler.Value {
	res, err := compiler.InferNodeOutput(node)
	if err != nil {
		return b.fail(err)
	}
	out := node.Outputs[0]
	out.DType = res.DType
	// Salin dengan mempertahankan nil (belum diketahui) vs kosong non-nil
	// (rank-0); append(nil, ...) akan mengubah rank-0 menjadi nil.
	if res.Shape != nil {
		out.Shape = make([]int64, len(res.Shape))
		copy(out.Shape, res.Shape)
	} else {
		out.Shape = nil
	}
	return out
}

func (b *Builder) apply(op compiler.OpType, inputs ...*compiler.Value) *compiler.Value {
	if !b.ready() {
		return nil
	}
	for i, in := range inputs {
		if !b.checkValue(in, fmt.Sprintf("op %s input %d", op, i)) {
			return nil
		}
	}
	node, err := b.graph.AddNode(op, inputs...)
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

// Add merekam penjumlahan element-wise (broadcast mengikuti kontrak IR).
func (b *Builder) Add(a, c *compiler.Value) *compiler.Value {
	return b.apply(compiler.OpAdd, a, c)
}

// Mul merekam perkalian element-wise.
func (b *Builder) Mul(a, c *compiler.Value) *compiler.Value {
	return b.apply(compiler.OpMul, a, c)
}

// Sub merekam pengurangan element-wise.
func (b *Builder) Sub(a, c *compiler.Value) *compiler.Value {
	return b.apply(compiler.OpSub, a, c)
}

// Div merekam pembagian element-wise.
func (b *Builder) Div(a, c *compiler.Value) *compiler.Value {
	return b.apply(compiler.OpDiv, a, c)
}

// MatMul merekam perkalian matriks rank>=2 dengan broadcast batch.
func (b *Builder) MatMul(a, c *compiler.Value) *compiler.Value {
	return b.apply(compiler.OpMatMul, a, c)
}

// Relu merekam aktivasi rectified linear unit.
func (b *Builder) Relu(a *compiler.Value) *compiler.Value {
	return b.apply(compiler.OpRelu, a)
}

// Sigmoid merekam aktivasi sigmoid logistik.
func (b *Builder) Sigmoid(a *compiler.Value) *compiler.Value {
	return b.apply(compiler.OpSigmoid, a)
}

// Tanh merekam aktivasi tangen hiperbolik.
func (b *Builder) Tanh(a *compiler.Value) *compiler.Value {
	return b.apply(compiler.OpTanh, a)
}

// Sqrt merekam akar kuadrat element-wise.
func (b *Builder) Sqrt(a *compiler.Value) *compiler.Value {
	return b.apply(compiler.OpSqrt, a)
}

// Reshape merekam perubahan bentuk eksplisit dengan target shape statis
// (tanpa dimensi negatif/dinamis, sesuai kontrak IR).
func (b *Builder) Reshape(a *compiler.Value, shape []int64) *compiler.Value {
	if !b.ready() {
		return nil
	}
	target := make([]int, len(shape))
	for i, d := range shape {
		if d < 0 || d > int64(math.MaxInt) {
			return b.fail(fmt.Errorf("%w: reshape target dim %d out of range", errs.ErrInvalidShape, d))
		}
		target[i] = int(d)
	}
	return b.applyAttrs(compiler.OpReshape, compiler.NodeAttrs{compiler.AttrShape: target}, a)
}

// Transpose merekam permutasi sumbu eksplisit.
func (b *Builder) Transpose(a *compiler.Value, perm []int) *compiler.Value {
	return b.applyAttrs(compiler.OpTranspose, compiler.NodeAttrs{compiler.AttrPerm: perm}, a)
}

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
