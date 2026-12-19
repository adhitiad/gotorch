package compiler

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Perbandingan memakai approxEqual bersama (differential_test.go): toleransi
// absolut 1e-5 / relatif 1e-4 menyerap pembulatan float32 per-op pada graph
// (kernel compute menghitung float64 lalu dibulatkan ke storage) versus
// referensi eager skalar float64.

// TestTracerCapturedMatchesScalarEager membuktikan graph yang DIREKAM tracer
// (memakai method op baru: Sigmoid/Sub/Div/Sqrt/Tanh/Exp/Log/Sum/Mean/Relu/Mul)
// saat dieksekusi RunEager menghasilkan nilai yang sama dengan referensi eager
// skalar yang dihitung langsung dalam float64. Ini bukti parity tracer-vs-eager.
func TestTracerCapturedMatchesScalarEager(t *testing.T) {
	cases := []struct {
		name   string
		build  func(tr *Tracer) (inputs []*Value, out *Value)
		inputs [][]float32
		expect func(vals [][]float32) []float32
	}{
		{
			name: "gating-sum",
			build: func(tr *Tracer) ([]*Value, *Value) {
				x := tr.Input(dtype.Float32, []int64{4})
				y := tr.Input(dtype.Float32, []int64{4})
				s := tr.Sigmoid(x)
				g := tr.Mul(s, y)
				r := tr.Relu(g)
				return []*Value{x, y}, tr.Sum(r)
			},
			inputs: [][]float32{{-2, -0.5, 0.5, 2}, {1, 2, 0.5, -1}},
			expect: func(v [][]float32) []float32 {
				x, y := v[0], v[1]
				var acc float64
				for i := range x {
					s := 1.0 / (1.0 + math.Exp(float64(-x[i])))
					g := s * float64(y[i])
					if g > 0 {
						acc += g
					}
				}
				return []float32{float32(acc)}
			},
		},
		{
			name: "arith-tanh",
			build: func(tr *Tracer) ([]*Value, *Value) {
				x := tr.Input(dtype.Float32, []int64{4})
				y := tr.Input(dtype.Float32, []int64{4})
				d := tr.Sub(x, y)
				q := tr.Div(d, y)
				s := tr.Sqrt(q)
				return []*Value{x, y}, tr.Tanh(s)
			},
			// x>y>0 sehingga Sub>0 dan Div>0 (Sqrt aman).
			inputs: [][]float32{{5, 6, 8, 10}, {1, 2, 4, 5}},
			expect: func(v [][]float32) []float32 {
				x, y := v[0], v[1]
				out := make([]float32, len(x))
				for i := range x {
					d := float64(x[i]) - float64(y[i])
					q := d / float64(y[i])
					out[i] = float32(math.Tanh(math.Sqrt(q)))
				}
				return out
			},
		},
		{
			name: "exp-log-mean",
			build: func(tr *Tracer) ([]*Value, *Value) {
				x := tr.Input(dtype.Float32, []int64{4})
				e := tr.Exp(x)
				l := tr.Log(e) // Log(Exp(x)) ~= x
				return []*Value{x}, tr.Mean(l)
			},
			inputs: [][]float32{{1, 2, 3, 4}},
			expect: func(v [][]float32) []float32 {
				x := v[0]
				var acc float64
				for _, xi := range x {
					acc += float64(xi)
				}
				return []float32{float32(acc / float64(len(x)))}
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var inVals []*Value
			var marker *Value
			g, err := Capture("parity-"+tc.name, func(tr *Tracer) {
				ins, out := tc.build(tr)
				inVals = ins
				marker = tr.Output(out)
			})
			if err != nil {
				t.Fatalf("Capture: %v", err)
			}
			if len(inVals) != len(tc.inputs) {
				t.Fatalf("input count = %d, want %d", len(inVals), len(tc.inputs))
			}

			tensors := make(map[ValueID]any, len(inVals))
			opened := make([]*tensor.Tensor, 0, len(inVals))
			for i, v := range inVals {
				tv, terr := tensor.From[float32](tc.inputs[i], int64(len(tc.inputs[i])))
				if terr != nil {
					t.Fatalf("tensor.From input %d: %v", i, terr)
				}
				opened = append(opened, tv)
				tensors[v.ID] = tv
			}
			defer func() {
				for _, tv := range opened {
					tv.Close()
				}
			}()

			outs, rerr := RunEager(context.Background(), g, tensors)
			if rerr != nil {
				t.Fatalf("RunEager: %v", rerr)
			}
			outT, ok := outs[marker.ID]
			if !ok {
				t.Fatal("output tensor tidak ditemukan")
			}
			got, rerr := tensor.Read[float32](outT)
			if rerr != nil {
				t.Fatalf("read output: %v", rerr)
			}
			outT.Close()

			want := tc.expect(tc.inputs)
			if len(got) != len(want) {
				t.Fatalf("output len = %d, want %d", len(got), len(want))
			}
			for i := range got {
				if !approxEqual(got[i], want[i]) {
					t.Errorf("parity[%d] = %v, want %v", i, got[i], want[i])
				}
			}
		})
	}
}
