package compiler

import (
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
)

func findExplainStepByOp(t *testing.T, explain PlanExplanation, op OpType) StepExplanation {
	t.Helper()
	for _, step := range explain.Steps {
		if step.Op == op {
			return step
		}
	}
	t.Fatalf("explain step with op %s not found", op)
	return StepExplanation{}
}

func buildFlatAddGraph(t *testing.T, dims []int64) *Graph {
	t.Helper()
	g := NewGraph("selection-reason-add")
	a, err := g.AddValue(dtype.Float32, dims)
	if err != nil {
		t.Fatalf("AddValue a: %v", err)
	}
	b, err := g.AddValue(dtype.Float32, dims)
	if err != nil {
		t.Fatalf("AddValue b: %v", err)
	}
	add, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	if _, err := g.AddNode(OpOutput, add.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	if err := AssignInferredOutputs(g); err != nil {
		t.Fatalf("AssignInferredOutputs: %v", err)
	}
	return g
}

// TestPlanExplainSelectionReason: default preference memilih Reference atas
// coverage statik, SIMD memakai shape-gate di atas ambang, dan marker graf
// dilaporkan terpisah.
func TestPlanExplainSelectionReason(t *testing.T) {
	plan, err := LowerGraph(buildFlatAddGraph(t, []int64{8, 8}), NewKernelSelector(nil), 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	explain := plan.Explain()
	addStep := findExplainStepByOp(t, explain, OpAdd)
	if addStep.Backend != compute.BackendReference || addStep.SelectionReason != SelectionReasonCoverageMatch {
		t.Fatalf("add step = backend %v reason %q, want Reference/coverage-match", addStep.Backend, addStep.SelectionReason)
	}
	if outStep := findExplainStepByOp(t, explain, OpOutput); outStep.SelectionReason != SelectionReasonGraphMarker {
		t.Fatalf("output reason = %q, want graph-marker", outStep.SelectionReason)
	}

	simdFirst := NewKernelSelector(BackendPreference{compute.BackendSIMD, compute.BackendReference})
	large, err := LowerGraph(buildFlatAddGraph(t, []int64{8, 8}), simdFirst, 1)
	if err != nil {
		t.Fatalf("LowerGraph large: %v", err)
	}
	largeAdd := findExplainStepByOp(t, large.Explain(), OpAdd)
	if largeAdd.Backend != compute.BackendSIMD || largeAdd.SelectionReason != SelectionReasonShapeGate {
		t.Fatalf("large add = backend %v reason %q, want SIMD/shape-gate", largeAdd.Backend, largeAdd.SelectionReason)
	}

	small, err := LowerGraph(buildFlatAddGraph(t, []int64{2}), simdFirst, 1)
	if err != nil {
		t.Fatalf("LowerGraph small: %v", err)
	}
	smallAdd := findExplainStepByOp(t, small.Explain(), OpAdd)
	if smallAdd.Backend != compute.BackendReference || smallAdd.FallbackReason == "" {
		t.Fatalf("small add = backend %v fallback %q, want Reference with visible fallback", smallAdd.Backend, smallAdd.FallbackReason)
	}
}

// TestPlanExplainSpecializationKey: kunci deterministik, stabil antar graf
// ekuivalen, dan berubah saat preferensi/worker/shape berubah, serta
// dipertahankan saat plan di-remap dari cache.
func TestPlanExplainSpecializationKey(t *testing.T) {
	selector := NewKernelSelector(nil)
	first, err := LowerGraph(buildFlatAddGraph(t, []int64{8, 8}), selector, 1)
	if err != nil {
		t.Fatal(err)
	}
	second, err := LowerGraph(buildFlatAddGraph(t, []int64{8, 8}), selector, 1)
	if err != nil {
		t.Fatal(err)
	}
	keyA := first.Explain().SpecializationKey
	keyB := second.Explain().SpecializationKey
	if keyA == "" || !strings.HasPrefix(keyA, "fp=") || !strings.Contains(keyA, "|ir=") {
		t.Fatalf("specialization key %q is not the semantic cache identity", keyA)
	}
	if keyA != keyB {
		t.Fatalf("equivalent graphs produced different keys: %q vs %q", keyA, keyB)
	}
	workers, err := LowerGraph(buildFlatAddGraph(t, []int64{8, 8}), selector, 2)
	if err != nil {
		t.Fatal(err)
	}
	if workers.Explain().SpecializationKey == keyA {
		t.Fatal("key unchanged when maxWorkers changed")
	}
	shape, err := LowerGraph(buildFlatAddGraph(t, []int64{4, 4}), selector, 1)
	if err != nil {
		t.Fatal(err)
	}
	if shape.Explain().SpecializationKey == keyA {
		t.Fatal("key unchanged when graph shape changed")
	}
}

// TestSpecializationKeySurvivesCacheRemap: plan hasil cache hit mempertahankan
// specialization key dan selection reason.
func TestSpecializationKeySurvivesCacheRemap(t *testing.T) {
	cache := NewUnboundedCompileCache()
	selector := NewKernelSelector(nil)
	first, err := LowerGraphCached(buildFlatAddGraph(t, []int64{8, 8}), selector, 1, cache, nil, CompileCacheOptions{MaxWorkers: 1})
	if err != nil {
		t.Fatal(err)
	}
	hit, err := LowerGraphCached(buildFlatAddGraph(t, []int64{8, 8}), selector, 1, cache, nil, CompileCacheOptions{MaxWorkers: 1})
	if err != nil {
		t.Fatal(err)
	}
	if first.GraphID() == hit.GraphID() {
		t.Fatal("remapped plan reuses the original graph ID; test cannot detect drift")
	}
	if got, want := hit.Explain().SpecializationKey, first.Explain().SpecializationKey; got != want {
		t.Fatalf("remapped key = %q, want %q", got, want)
	}
	if got, want := findExplainStepByOp(t, hit.Explain(), OpAdd).SelectionReason, findExplainStepByOp(t, first.Explain(), OpAdd).SelectionReason; got != want {
		t.Fatalf("remapped reason = %q, want %q", got, want)
	}
}
