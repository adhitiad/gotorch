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
