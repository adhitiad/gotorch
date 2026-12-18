package compiler

import (
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
)

func buildCacheSelectorGraph(t *testing.T) *Graph {
	t.Helper()
	g := NewGraph("cache-selector-test")
	a, err := g.AddValue(dtype.Float32, []int64{8, 8})
	if err != nil {
		t.Fatal(err)
	}
	b, err := g.AddValue(dtype.Float32, []int64{8, 8})
	if err != nil {
		t.Fatal(err)
	}
	add, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := g.AddNode(OpOutput, add.Outputs[0]); err != nil {
		t.Fatal(err)
	}
	return g
}

func addStepBackend(t *testing.T, plan *ExecutionPlan) compute.BackendKind {
	t.Helper()
	for _, step := range plan.Steps() {
		if step.Op == OpAdd {
			return step.Backend
		}
	}
	t.Fatal("add step not found in plan")
	return compute.BackendInvalid
}

// Regresi D5-5: identitas cache LowerGraphCached harus mengikuti
// selector yang benar-benar melowering, bukan BackendPreference
// opsi yang konflik. Sebelum fix, plan SIMD tersimpan di bawah
// kunci Reference dan disajikan sebagai hit ke selector Reference.
func TestLowerGraphCachedIdentityFollowsSelector(t *testing.T) {
	cache := NewUnboundedCompileCache()
	opts := CompileCacheOptions{BackendPreference: []compute.BackendKind{compute.BackendReference}}

	simdFirst := NewKernelSelector(BackendPreference{compute.BackendSIMD, compute.BackendReference})
	planA, err := LowerGraphCached(buildCacheSelectorGraph(t), simdFirst, 1, cache, nil, opts)
	if err != nil {
		t.Fatal(err)
	}
	if got := addStepBackend(t, planA); got != compute.BackendSIMD {
		t.Fatalf("selector SIMD-first add backend = %v, want SIMD", got)
	}

	refOnly := NewKernelSelector(BackendPreference{compute.BackendReference})
	planB, err := LowerGraphCached(buildCacheSelectorGraph(t), refOnly, 1, cache, nil, opts)
	if err != nil {
		t.Fatal(err)
	}
	if got := addStepBackend(t, planB); got != compute.BackendReference {
		t.Fatalf("selector Reference-only add backend = %v, want Reference (cache menyajikan plan backend lain)", got)
	}
}
