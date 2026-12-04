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

// Apply merekam satu node untuk op yang terdaftar di registry. Op yang tidak
// dikenal, input nil, atau value dari graph lain ditolak secara eksplisit.
func (t *Tracer) Apply(op OpType, inputs ...*Value) *Value {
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
	node, err := t.graph.AddNode(op, inputs...)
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
