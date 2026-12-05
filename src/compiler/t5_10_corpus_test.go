package compiler

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

// t510Case adalah satu entri korpus graf yang didukung: graf terbangun,
// input per ValueID (tensor dibuat per kasus di dalam test), selesai dibangun.
type t510Case struct {
	name   string
	build  func(t *testing.T) (*Graph, map[ValueID][]float64, map[ValueID][]int64)
	inputs func(t *testing.T) map[ValueID]any
}

// corpusGraphBuilders mendeklarasikan matriks workload graf yang wajib
// compile dan run end-to-end (T5.10). Setiap kasus dibandingkan terhadap
// eksekusi eager dari clone graf yang sama.
func t510Corpus() []t510Case {
	return []t510Case{
		{
			name: "elementwise-chain",
			build: func(t *testing.T) (*Graph, map[ValueID][]float64, map[ValueID][]int64) {
				g := NewGraph("corpus-elementwise")
				a, _ := g.AddValue(dtype.Float32, []int64{4})
				b, _ := g.AddValue(dtype.Float32, []int64{4})
				c, _ := g.AddValue(dtype.Float32, []int64{4})
				mul, err := g.AddNode(OpMul, a, b)
				if err != nil {
					t.Fatal(err)
				}
				add, err := g.AddNode(OpAdd, mul.Outputs[0], c)
				if err != nil {
					t.Fatal(err)
				}
				rl, err := g.AddNode(OpRelu, add.Outputs[0])
				if err != nil {
					t.Fatal(err)
				}
				if _, err := g.AddNode(OpOutput, rl.Outputs[0]); err != nil {
					t.Fatal(err)
				}
				return g, map[ValueID][]float64{
					a.ID: {-1, 2, -3, 4}, b.ID: {2, -2, 3, -1}, c.ID: {1, 1, -2, 0},
				}, map[ValueID][]int64{a.ID: {4}, b.ID: {4}, c.ID: {4}}
			},
		},
		{
			name: "mlp-matmul",
			build: func(t *testing.T) (*Graph, map[ValueID][]float64, map[ValueID][]int64) {
				g := NewGraph("corpus-mlp")
				x, _ := g.AddValue(dtype.Float32, []int64{1, 2})
				w1, _ := g.AddValue(dtype.Float32, []int64{2, 2})
				b1, _ := g.AddValue(dtype.Float32, []int64{1, 2})
				w2, _ := g.AddValue(dtype.Float32, []int64{2, 1})
				mm1, _ := g.AddNode(OpMatMul, x, w1)
				add1, err := g.AddNode(OpAdd, mm1.Outputs[0], b1)
				if err != nil {
					t.Fatal(err)
				}
				rl, err := g.AddNode(OpRelu, add1.Outputs[0])
				if err != nil {
					t.Fatal(err)
				}
				mm2, err := g.AddNode(OpMatMul, rl.Outputs[0], w2)
				if err != nil {
					t.Fatal(err)
				}
				if _, err := g.AddNode(OpOutput, mm2.Outputs[0]); err != nil {
					t.Fatal(err)
				}
				return g, map[ValueID][]float64{
					x.ID: {1, -1}, w1.ID: {1, 2, 3, 4}, b1.ID: {0.5, -1}, w2.ID: {2, 1},
				}, map[ValueID][]int64{x.ID: {1, 2}, w1.ID: {2, 2}, b1.ID: {1, 2}, w2.ID: {2, 1}}
			},
		},
		{
			name: "broadcast-add",
			build: func(t *testing.T) (*Graph, map[ValueID][]float64, map[ValueID][]int64) {
				g := NewGraph("corpus-broadcast")
				a, _ := g.AddValue(dtype.Float32, []int64{2, 1})
				b, _ := g.AddValue(dtype.Float32, []int64{1, 3})
				add, err := g.AddNode(OpAdd, a, b)
				if err != nil {
					t.Fatal(err)
				}
				if _, err := g.AddNode(OpOutput, add.Outputs[0]); err != nil {
					t.Fatal(err)
				}
				return g, map[ValueID][]float64{
					a.ID: {1, 2}, b.ID: {10, 20, 30},
				}, map[ValueID][]int64{a.ID: {2, 1}, b.ID: {1, 3}}
			},
		},
		{
			name: "transpose",
			build: func(t *testing.T) (*Graph, map[ValueID][]float64, map[ValueID][]int64) {
				g := NewGraph("corpus-transpose")
				v, _ := g.AddValue(dtype.Float32, []int64{2, 3})
				n, err := g.AddNodeWithAttrs(OpTranspose, NodeAttrs{AttrPerm: []int{1, 0}}, v)
				if err != nil {
					t.Fatal(err)
				}
				if _, err := g.AddNode(OpOutput, n.Outputs[0]); err != nil {
					t.Fatal(err)
				}
				return g, map[ValueID][]float64{v.ID: {1, 2, 3, 4, 5, 6}},
					map[ValueID][]int64{v.ID: {2, 3}}
			},
		},
		{
			name: "sum-axes",
			build: func(t *testing.T) (*Graph, map[ValueID][]float64, map[ValueID][]int64) {
				g := NewGraph("corpus-sumaxes")
				v, _ := g.AddValue(dtype.Float32, []int64{2, 3})
				n, err := g.AddNodeWithAttrs(OpSumAxes, NodeAttrs{AttrAxes: []int{1}}, v)
				if err != nil {
					t.Fatal(err)
				}
				if _, err := g.AddNode(OpOutput, n.Outputs[0]); err != nil {
					t.Fatal(err)
				}
				return g, map[ValueID][]float64{v.ID: {1, 2, 3, 4, 5, 6}},
					map[ValueID][]int64{v.ID: {2, 3}}
			},
		},
		{
			name: "softmax",
			build: func(t *testing.T) (*Graph, map[ValueID][]float64, map[ValueID][]int64) {
				g := NewGraph("corpus-softmax")
				v, _ := g.AddValue(dtype.Float32, []int64{2, 3})
				n, err := g.AddNode(OpSoftmax, v)
				if err != nil {
					t.Fatal(err)
				}
				if _, err := g.AddNode(OpOutput, n.Outputs[0]); err != nil {
					t.Fatal(err)
				}
				return g, map[ValueID][]float64{v.ID: {1, 2, 3, 4, 5, 6}},
					map[ValueID][]int64{v.ID: {2, 3}}
			},
		},
		{
			name: "constant-mul",
			build: func(t *testing.T) (*Graph, map[ValueID][]float64, map[ValueID][]int64) {
				g := NewGraph("corpus-constant")
				x, _ := g.AddValue(dtype.Float32, []int64{2})
				k, _ := g.AddValue(dtype.Float32, []int64{2})
				if err := g.SetConstantValue(k.ID, []float64{3, -2}); err != nil {
					t.Fatal(err)
				}
				mul, err := g.AddNode(OpMul, x, k)
				if err != nil {
					t.Fatal(err)
				}
				if _, err := g.AddNode(OpOutput, mul.Outputs[0]); err != nil {
					t.Fatal(err)
				}
				return g, map[ValueID][]float64{x.ID: {2, 5}},
					map[ValueID][]int64{x.ID: {2}}
			},
		},
	}
}

// TestSessionCorpusCompiledVsEagerClone membuktikan item 2/3/8: setiap graf
// dalam matriks korpus terkompilasi dan berjalan end-to-end melalui sesi,
// dan hasilnya cocok dengan eksekusi eager dari clone graf (referensi).
func TestSessionCorpusCompiledVsEagerClone(t *testing.T) {
	session := NewSession(SessionConfig{})
	if err := session.Start(context.Background()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer session.Close()

	for _, tc := range t510Corpus() {
		t.Run(tc.name, func(t *testing.T) {
			g, vals, shapes := tc.build(t)
			if err := AssignInferredOutputs(g); err != nil {
				t.Fatalf("AssignInferredOutputs: %v", err)
			}
			clone, err := g.Clone()
			if err != nil {
				t.Fatalf("Clone: %v", err)
			}
			inputs := make(map[ValueID]any, len(vals))
			var owned []*tensor.Tensor
			defer func() {
				for _, tt := range owned {
					_ = tt.Close()
				}
			}()
			for id, v := range vals {
				tt, err := tensor.From[float32](f32s(v), shapes[id]...)
				if err != nil {
					t.Fatalf("tensor input %d: %v", id, err)
				}
				owned = append(owned, tt)
				inputs[id] = tt
			}

			compiled, err := session.Compile(context.Background(), g)
			if err != nil {
				t.Fatalf("Session.Compile: %v", err)
			}
			got, metrics := func() (map[ValueID]*tensor.Tensor, ExecutionMetrics) {
				outs, m, err := session.Run(context.Background(), compiled, inputs)
				if err != nil {
					t.Fatalf("Session.Run: %v", err)
				}
				return outs, m
			}()
			if metrics.Dispatches == 0 {
				t.Fatal("corpus run recorded no dispatches")
			}
			eager, err := RunEager(context.Background(), clone, inputs)
			if err != nil {
				t.Fatalf("RunEager(clone): %v", err)
			}
			if len(got) != len(eager) {
				t.Fatalf("output counts: compiled=%d eager=%d", len(got), len(eager))
			}
			for id, want := range eager {
				gotT, ok := got[id]
				if !ok {
					t.Fatalf("compiled missing output value %d", id)
				}
				assertTensorClose(t, gotT, want, 1e-5)
			}
		})
	}
	if session.Profile().PlansCompiled != int64(len(t510Corpus())) {
		t.Fatalf("plans compiled = %d, want corpus size %d", session.Profile().PlansCompiled, len(t510Corpus()))
	}
}

// BenchmarkSessionCompile adalah benchmark suite stabil untuk fase compile
// sesi yang terpisah dari eksekusi.
func BenchmarkSessionCompile(b *testing.B) {
	g, _, _ := buildT59AddMulGraph(&testing.T{}, false)
	session := NewSession(SessionConfig{})
	if err := session.Start(context.Background()); err != nil {
		b.Fatal(err)
	}
	defer session.Close()
	ctx := context.Background()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := session.Compile(ctx, g); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkSessionRunSteadyState mengukur steady-state sesi: kompilasi di
// luar timer, loop hanya eksekusi.
func BenchmarkSessionRunSteadyState(b *testing.B) {
	g, x, y := buildT59AddMulGraph(&testing.T{}, false)
	session := NewSession(SessionConfig{})
	if err := session.Start(context.Background()); err != nil {
		b.Fatal(err)
	}
	defer session.Close()
	ctx := context.Background()
	compiled, err := session.Compile(ctx, g)
	if err != nil {
		b.Fatal(err)
	}
	tx := tensorFloat32(&testing.T{}, 2, 2)
	defer tx.Close()
	ty := tensorFloat32(&testing.T{}, 3, 3)
	defer ty.Close()
	inputs := map[ValueID]any{x.ID: tx, y.ID: ty}
	if _, _, err := session.Run(ctx, compiled, inputs); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		outs, _, err := session.Run(ctx, compiled, inputs)
		if err != nil {
			b.Fatal(err)
		}
		for _, tt := range outs {
			_ = tt.Close()
		}
	}
}
