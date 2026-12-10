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
//   - Operasi yang tidak ada di matriks dukungan gagal di waktu lowering
//     dengan ErrUnsupportedOperation; tidak ada fallback senyap.
package nncompile

import (
	"fmt"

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
}

// NewBuilder membuat Builder baru atas graph bernama name.
func NewBuilder(name string) *Builder {
	return &Builder{graph: compiler.NewGraph(name), linearUse: make(map[*nn.Linear]bool)}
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

// ConstantParameter menurunkan parameter nn sebagai konstanta graph:
// snapshot nilai parameter saat ini disalin (defensif) ke tabel konstanta
// graph. Nilai TIDAK ditandai sebagai parameter, sehingga pass/fusion
// memperlakukannya immutable. Snapshot tidak berubah ketika parameter
// eager diperbarui kemudian; turunkan ulang untuk nilai baru.
func (b *Builder) ConstantParameter(parameter *nn.Parameter) *compiler.Value {
	if !b.ready() {
		return nil
	}
	if parameter == nil {
		return b.fail(fmt.Errorf("%w: nil nn parameter", errs.ErrInvalidArgument))
	}
	snapshot, err := parameter.Snapshot()
	if err != nil {
		return b.fail(err)
	}
	defer snapshot.Close()
	meta, err := snapshot.Metadata()
	if err != nil {
		return b.fail(err)
	}
	dt := meta.DType()
	if dt != dtype.Float32 && dt != dtype.Float64 {
		return b.fail(fmt.Errorf("%w: parameter %q dtype %s, supported float32/float64 only", errs.ErrUnsupportedDType, parameter.Name(), dt))
	}
	values, err := tensorFloatValues(snapshot)
	if err != nil {
		return b.fail(err)
	}
	shape := meta.Shape().Dims()
	value, err := b.graph.AddValue(dt, shape)
	if err != nil {
		return b.fail(err)
	}
	node, err := b.graph.AddNode(compiler.OpConstant)
	if err != nil {
		return b.fail(err)
	}
	// AddNode membuat output value baru; nilai konstanta harus melekat
	// pada output node tersebut, bukan pada value yang kita buat sendiri.
	// Keduanya memiliki shape/dtype yang identik, dan value buatan kita
	// dibuang (tidak terhubung) bila tidak dipakai di mana pun; agar graph
	// tetap bersih, kita ikat konstanta pada output node dan kembalikan
	// output node itu.
	out := node.Outputs[0]
	out.DType = dt
	out.Shape = append([]int64(nil), shape...)
	if err := b.graph.SetConstantValue(out.ID, values); err != nil {
		return b.fail(err)
	}
	_ = value
	return out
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
	if op == compiler.OpOutput {
		b.outputs = append(b.outputs, node.Outputs[0].ID)
	}
	return node.Outputs[0]
}

// Add merekam penjumlahan element-wise (broadcast mengikuti kontrak IR).
func (b *Builder) Add(a, c *compiler.Value) *compiler.Value {
	return b.apply(compiler.OpAdd, a, c)
}

// Mul merekam perkalian element-wise.
func (b *Builder) Mul(a, c *compiler.Value) *compiler.Value {
	return b.apply(compiler.OpMul, a, c)
}

// MatMul merekam perkalian matriks rank>=2 dengan broadcast batch.
func (b *Builder) MatMul(a, c *compiler.Value) *compiler.Value {
	return b.apply(compiler.OpMatMul, a, c)
}

// Relu merekam aktivasi rectified linear unit.
func (b *Builder) Relu(a *compiler.Value) *compiler.Value {
	return b.apply(compiler.OpRelu, a)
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
	if op == compiler.OpOutput {
		b.outputs = append(b.outputs, node.Outputs[0].ID)
	}
	return node.Outputs[0]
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

// Activation menurunkan *nn.Activation yang op-nya memiliki padanan IR
// terdaftar (saat ini hanya ReLU). Varian lain (Sigmoid/Tanh/GELU/
// GELU-tanh/SiLU) ditolak eksplisit dengan ErrUnsupportedOperation
// sampai skema IR-nya ada; tidak pernah didekati diam-diam.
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
	default:
		return b.fail(fmt.Errorf("%w: nn activation %q has no compiler lowering", errs.ErrUnsupportedOperation, layer.OpName()))
	}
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
// apa pun yang disediakan pemanggil lewat mapping). Peta mengikuti
// kontrak SetInputValue engine: pemanggil tetap pemilik tensor yang
// disematkan dan harus menutupnya sendiri setelah eksekusi selesai.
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
		"nn.Activation:relu",
		"nn.BiasAdd (via add)",
		"nn.Softmax",
		"nn.Reshape/Transpose/MatMul (functional, via IR ops)",
	}
}
