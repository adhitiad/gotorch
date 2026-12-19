package compiler

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

// Tracer merekam operasi yang didukung ke dalam Graph baru. Fungsi yang
// diberikan ke Capture berjalan terhadap handle simbolik *Value; setiap
// pemanggilan operasi yang didukung menambahkan satu node IR.
//
// Tracer bersifat simbolik: ia merekam operasi yang ditulis di dalam callback,
// bukan memotong eksekusi tensor eager. Tracer tidak aman dipakai konkuren dan
// hanya boleh digunakan di dalam callback Capture.
type Tracer struct {
	graph   *Graph
	outputs []ValueID
	err     error
	done    bool
}

// Capture membuat graph dengan menjalankan fn memakai Tracer. Capture
// mewajibkan minimal satu pemanggilan Output, lalu melakukan inferensi
// dtype/shape dan validasi penuh sebelum mengembalikan graph. Graph hasil siap
// dipakai NewExecutionPlan. Jika terjadi error perekaman atau inferensi,
// Capture mengembalikan nil dan error pertama.
func Capture(name string, fn func(*Tracer)) (*Graph, error) {
	if fn == nil {
		return nil, fmt.Errorf("%w: nil capture function", errs.ErrInvalidArgument)
	}
	tracer := &Tracer{graph: NewGraph(name)}
	fn(tracer)
	tracer.done = true
	if tracer.err != nil {
		return nil, tracer.err
	}
	if len(tracer.outputs) == 0 {
		return nil, fmt.Errorf("%w: trace %q recorded no outputs", errs.ErrInvalidArgument, name)
	}
	if err := AssignInferredOutputs(tracer.graph); err != nil {
		return nil, fmt.Errorf("%w: capture %q: %w", errs.ErrInvalidArgument, name, err)
	}
	return tracer.graph, nil
}

// Input menambahkan nilai input graph yang tidak diproduksi node (placeholder
// eksternal) dengan dtype dan shape yang diberikan. Nilai yang dikembalikan
// adalah handle simbolik, bukan tensor berisi data.
func (t *Tracer) Input(dType dtype.DType, shape []int64) *Value {
	if !t.ready() {
		return nil
	}
	value, err := t.graph.AddValue(dType, shape)
	if err != nil {
		return t.fail(fmt.Errorf("input: %w", err))
	}
	return value
}

// Apply merekam satu node untuk op yang terdaftar di registry tanpa atribut.
// Op yang tidak dikenal, input nil, atau value dari graph lain ditolak secara
// eksplisit.
func (t *Tracer) Apply(op OpType, inputs ...*Value) *Value {
	return t.ApplyWithAttrs(op, nil, inputs...)
}

// ApplyWithAttrs merekam satu node dengan atribut (mis. axes/perm/shape/axis/
// epsilon) untuk op yang terdaftar di registry. Op yang tidak dikenal, input
// nil, atau value dari graph lain ditolak secara eksplisit. Ini adalah entry
// point generik bagi op yang membutuhkan atribut; method khusus di bawah
// (Softmax/Reshape/dll.) hanyalah pembungkus bertipe di atasnya.
func (t *Tracer) ApplyWithAttrs(op OpType, attrs NodeAttrs, inputs ...*Value) *Value {
	if !t.ready() {
		return nil
	}
	if _, ok := LookupOpSchema(op); !ok {
		return t.fail(fmt.Errorf("%w: op %q is not registered", errs.ErrUnsupportedOperation, op))
	}
	for i, input := range inputs {
		if input == nil {
			return t.fail(fmt.Errorf("%w: op %q input %d is nil", errs.ErrInvalidArgument, op, i))
		}
		registered, ok := t.graph.values[input.ID]
		if !ok || registered != input {
			return t.fail(fmt.Errorf("%w: op %q input %d references a value outside this trace", errs.ErrValueNotFound, op, i))
		}
	}
	node, err := t.graph.AddNodeWithAttrs(op, attrs, inputs...)
	if err != nil {
		return t.fail(err)
	}
	if op == OpOutput {
		t.outputs = append(t.outputs, node.Outputs[0].ID)
	}
	return node.Outputs[0]
}

// Add merekam penjumlahan element-wise.
func (t *Tracer) Add(a, b *Value) *Value { return t.Apply(OpAdd, a, b) }

// Mul merekam perkalian element-wise.
func (t *Tracer) Mul(a, b *Value) *Value { return t.Apply(OpMul, a, b) }

// MatMul merekam perkalian matriks.
func (t *Tracer) MatMul(a, b *Value) *Value { return t.Apply(OpMatMul, a, b) }

// Relu merekam aktivasi rectified linear unit.
func (t *Tracer) Relu(a *Value) *Value { return t.Apply(OpRelu, a) }

// Sub merekam pengurangan element-wise.
func (t *Tracer) Sub(a, b *Value) *Value { return t.Apply(OpSub, a, b) }

// Div merekam pembagian element-wise.
func (t *Tracer) Div(a, b *Value) *Value { return t.Apply(OpDiv, a, b) }

// Sigmoid merekam aktivasi sigmoid logistik.
func (t *Tracer) Sigmoid(a *Value) *Value { return t.Apply(OpSigmoid, a) }

// Tanh merekam aktivasi tangen hiperbolik.
func (t *Tracer) Tanh(a *Value) *Value { return t.Apply(OpTanh, a) }

// Exp merekam eksponens natural.
func (t *Tracer) Exp(a *Value) *Value { return t.Apply(OpExp, a) }

// Log merekam logaritma natural.
func (t *Tracer) Log(a *Value) *Value { return t.Apply(OpLog, a) }

// Sqrt merekam akar kuadrat.
func (t *Tracer) Sqrt(a *Value) *Value { return t.Apply(OpSqrt, a) }

// Sum merekam reduksi penuh menjadi skalar rank-0.
func (t *Tracer) Sum(a *Value) *Value { return t.Apply(OpSum, a) }

// Mean merekam rata-rata penuh menjadi skalar rank-0.
func (t *Tracer) Mean(a *Value) *Value { return t.Apply(OpMean, a) }

// Softmax merekam softmax pada sumbu axis (atribut AttrAxis).
func (t *Tracer) Softmax(v *Value, axis int) *Value {
	return t.ApplyWithAttrs(OpSoftmax, NodeAttrs{AttrAxis: axis}, v)
}

// Reshape merekam reshape ke shape target eksak (atribut AttrShape).
func (t *Tracer) Reshape(v *Value, shape []int) *Value {
	return t.ApplyWithAttrs(OpReshape, NodeAttrs{AttrShape: shape}, v)
}

// Transpose merekam permutasi sumbu (atribut AttrPerm).
func (t *Tracer) Transpose(v *Value, perm []int) *Value {
	return t.ApplyWithAttrs(OpTranspose, NodeAttrs{AttrPerm: perm}, v)
}

// Concat merekam penggabungan dua tensor pada sumbu axis (atribut AttrAxis).
func (t *Tracer) Concat(a, b *Value, axis int) *Value {
	return t.ApplyWithAttrs(OpConcat, NodeAttrs{AttrAxis: axis}, a, b)
}

// LayerNorm merekam normalisasi sumbu terakhir: gamma*(x-mean)/sqrt(var+eps)
// + beta. Inputs x, gamma (scale), dan beta (bias) harus ber-dtype sama;
// epsilon (atribut AttrEpsilon) harus positif.
func (t *Tracer) LayerNorm(x, gamma, beta *Value, epsilon float64) *Value {
	return t.ApplyWithAttrs(OpLayerNorm, NodeAttrs{AttrEpsilon: epsilon}, x, gamma, beta)
}

// Conv2D merekam konvolusi 2D (NCHW cross-correlation). x dan w ber-rank 4;
// stride/padding/dilation adalah pasangan [h, w] (stride/dilation >= 1,
// padding >= 0); groups >= 1.
func (t *Tracer) Conv2D(x, w *Value, stride, padding, dilation []int, groups int) *Value {
	return t.ApplyWithAttrs(OpConv2D, NodeAttrs{
		AttrStride:   stride,
		AttrPadding:  padding,
		AttrDilation: dilation,
		AttrGroups:   groups,
	}, x, w)
}

// SumAxes merekam reduksi pada sumbu terpilih (atribut AttrAxes); axes kosong
// mereduksi seluruh dimensi. keepDims menahan sumbu tereduksi sebagai dimensi 1.
func (t *Tracer) SumAxes(v *Value, axes []int, keepDims bool) *Value {
	return t.ApplyWithAttrs(OpSumAxes, NodeAttrs{AttrAxes: axes, AttrKeepDims: keepDims}, v)
}

// MeanAxes merekam rata-rata pada sumbu terpilih (atribut AttrAxes/AttrKeepDims).
func (t *Tracer) MeanAxes(v *Value, axes []int, keepDims bool) *Value {
	return t.ApplyWithAttrs(OpMeanAxes, NodeAttrs{AttrAxes: axes, AttrKeepDims: keepDims}, v)
}

// Gather merekam pencarian baris gaya embedding: out[i...] = table[indices[i...]].
// table ber-rank 2 (float32/float64); indices ber-dtype int64.
func (t *Tracer) Gather(table, indices *Value) *Value {
	return t.Apply(OpGather, table, indices)
}

// Output menandai v sebagai output graph yang dapat dieksekusi dan
// mengembalikan value output tersebut.
func (t *Tracer) Output(v *Value) *Value {
	return t.Apply(OpOutput, v)
}

// ready melaporkan apakah tracer masih boleh merekam operasi. Error pertama
// disimpan agar Capture dapat mengembalikannya tanpa menimpa penyebab awal.
func (t *Tracer) ready() bool {
	if t == nil {
		return false
	}
	if t.done {
		t.fail(fmt.Errorf("%w: tracer already finished", errs.ErrInvalidState))
		return false
	}
	return t.err == nil
}

func (t *Tracer) fail(err error) *Value {
	if t.err == nil {
		t.err = err
	}
	return nil
}
