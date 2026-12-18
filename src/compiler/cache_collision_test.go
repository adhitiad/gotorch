package compiler

import (
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

func collisionGraph(t *testing.T, build func(g *Graph, a, b *Value)) *Graph {
	t.Helper()
	g := NewGraph("cache-collision")
	a, err := g.AddValue(dtype.Float32, []int64{4})
	if err != nil {
		t.Fatal(err)
	}
	b, err := g.AddValue(dtype.Float32, []int64{4})
	if err != nil {
		t.Fatal(err)
	}
	build(g, a, b)
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatal(err)
	}
	return g
}

func keyOfGraph(t *testing.T, g *Graph) string {
	t.Helper()
	key, err := CacheKeyForGraph(g, nil, CompileCacheOptions{MaxWorkers: 1}, nil)
	if err != nil {
		t.Fatalf("CacheKeyForGraph: %v", err)
	}
	return key.CompileCacheKeyString()
}

// TestCompileCacheKeyDistinguishesNearIdenticalGraphs memastikan graf yang
// hampir identik (op, shape, atau urutan node berbeda) tidak pernah berbagi
// kunci cache.
func TestCompileCacheKeyDistinguishesNearIdenticalGraphs(t *testing.T) {
	addThenRelu := collisionGraph(t, func(g *Graph, a, b *Value) {
		add, err := g.AddNode(OpAdd, a, b)
		if err != nil {
			t.Fatal(err)
		}
		relu, err := g.AddNode(OpRelu, add.Outputs[0])
		if err != nil {
			t.Fatal(err)
		}
		if _, err := g.AddNode(OpOutput, relu.Outputs[0]); err != nil {
			t.Fatal(err)
		}
	})
	mulThenRelu := collisionGraph(t, func(g *Graph, a, b *Value) {
		mul, err := g.AddNode(OpMul, a, b)
		if err != nil {
			t.Fatal(err)
		}
		relu, err := g.AddNode(OpRelu, mul.Outputs[0])
		if err != nil {
			t.Fatal(err)
		}
		if _, err := g.AddNode(OpOutput, relu.Outputs[0]); err != nil {
			t.Fatal(err)
		}
	})
	// Urutan operasi terbalik: relu(a) lalu add dengan b.
	reluThenAdd := collisionGraph(t, func(g *Graph, a, b *Value) {
		relu, err := g.AddNode(OpRelu, a)
		if err != nil {
			t.Fatal(err)
		}
		add, err := g.AddNode(OpAdd, relu.Outputs[0], b)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := g.AddNode(OpOutput, add.Outputs[0]); err != nil {
			t.Fatal(err)
		}
	})

	keyAddRelu := keyOfGraph(t, addThenRelu)
	if keyAddRelu == keyOfGraph(t, mulThenRelu) {
		t.Fatal("different ops share a cache key")
	}
	if keyAddRelu == keyOfGraph(t, reluThenAdd) {
		t.Fatal("different node order shares a cache key")
	}

	// Shape berbeda: graf yang sama dengan dimensi lain.
	wide := NewGraph("cache-collision-wide")
	a, _ := wide.AddValue(dtype.Float32, []int64{8})
	b, _ := wide.AddValue(dtype.Float32, []int64{8})
	add, _ := wide.AddNode(OpAdd, a, b)
	relu, _ := wide.AddNode(OpRelu, add.Outputs[0])
	_, _ = wide.AddNode(OpOutput, relu.Outputs[0])
	if err := AssignInferredOutputs(wide); err != nil {
		t.Fatal(err)
	}
	if keyAddRelu == keyOfGraph(t, wide) {
		t.Fatal("different shape shares a cache key")
	}
}

// TestCompileCacheNeverServesPlanForDifferentGraph memastikan cache tidak
// pernah menyajikan plan graf lain, termasuk saat dimensi berubah.
func TestCompileCacheNeverServesPlanForDifferentGraph(t *testing.T) {
	cache := NewCompileCache(1 << 20)
	selector := NewKernelSelector(nil)
	opts := CompileCacheOptions{MaxWorkers: 1}

	makeAdd := func(width int64) *Graph {
		g := NewGraph("collision-add")
		a, _ := g.AddValue(dtype.Float32, []int64{width})
		b, _ := g.AddValue(dtype.Float32, []int64{width})
		add, _ := g.AddNode(OpAdd, a, b)
		_, _ = g.AddNode(OpOutput, add.Outputs[0])
		if err := AssignInferredOutputs(g); err != nil {
			t.Fatal(err)
		}
		return g
	}
	small, err := LowerGraphCached(makeAdd(4), selector, 1, cache, nil, opts)
	if err != nil {
		t.Fatal(err)
	}
	wide, err := LowerGraphCached(makeAdd(8), selector, 1, cache, nil, opts)
	if err != nil {
		t.Fatal(err)
	}
	if small == wide {
		t.Fatal("cache returned the same plan for a different shape")
	}
	if got := wide.Steps()[0].Metadata.Shape; len(got) != 1 || got[0] != 8 {
		t.Fatalf("wide plan step shape = %v, want [8]", got)
	}
	// GetForGraph untuk graf yang tidak pernah di-Put harus miss.
	if plan, ok, err := cache.GetForGraph(makeAdd(16), opts, nil); err != nil || ok || plan != nil {
		t.Fatalf("GetForGraph(unseen) = %v, %v, %v; want miss", plan, ok, err)
	}
}
