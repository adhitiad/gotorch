package compiler

import (
	"runtime"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
)

func buildCPUFeatureAddGraph(t *testing.T, shape []int64) *Graph {
	t.Helper()
	g := NewGraph("cpu-feature-add")
	a, err := g.AddValue(dtype.Float32, shape)
	if err != nil {
		t.Fatalf("AddValue a: %v", err)
	}
	b, err := g.AddValue(dtype.Float32, shape)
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

func addStepBackendForCPUFeatureTest(t *testing.T, plan *ExecutionPlan) compute.BackendKind {
	t.Helper()
	for _, step := range plan.Steps() {
		if step.Op == OpAdd {
			return step.Backend
		}
	}
	t.Fatal("add step not found in plan")
	return compute.BackendInvalid
}

// TestKernelSelectorCPUFeaturesPopulated memastikan konstruktor menangkap
// snapshot fitur CPU proses (minimal architecture terisi).
func TestKernelSelectorCPUFeaturesPopulated(t *testing.T) {
	sel := NewKernelSelector(nil)
	if sel.cpuFeatures.Architecture != runtime.GOARCH {
		t.Fatalf("cpuFeatures.Architecture=%q, want %q", sel.cpuFeatures.Architecture, runtime.GOARCH)
	}
}

// TestKernelSelectorCPUSIMGateg: bila fitur CPU dasar tidak tersedia,
// selector tidak boleh memilih SIMD bahkan bila coverage statik dan ukuran
// output memenuhi syarat. Harus jatuh ke Reference.
func TestKernelSelectorCPUFeaturesSIMGating(t *testing.T) {
	large := buildCPUFeatureAddGraph(t, []int64{8, 8})

	// amd64 tanpa AVX2 / belum di-init → SIMD ditolak, Reference dipakai.
	sel := NewKernelSelector(BackendPreference{compute.BackendSIMD, compute.BackendReference})
	sel.cpuFeatures = compute.CPUFeatures{Architecture: "amd64", Initialized: false, AVX2: false}
	plan, err := LowerGraph(large, sel, 1)
	if err != nil {
		t.Fatal(err)
	}
	if got := addStepBackendForCPUFeatureTest(t, plan); got != compute.BackendReference {
		t.Fatalf("amd64 tanpa AVX2: add backend = %v, want Reference", got)
	}

	// amd64 dengan AVX2 + ukuran cukup → SIMD dipilih.
	sel2 := NewKernelSelector(BackendPreference{compute.BackendSIMD, compute.BackendReference})
	sel2.cpuFeatures = compute.CPUFeatures{Architecture: "amd64", Initialized: true, AVX2: true}
	plan2, err := LowerGraph(large, sel2, 1)
	if err != nil {
		t.Fatal(err)
	}
	if got := addStepBackendForCPUFeatureTest(t, plan2); got != compute.BackendSIMD {
		t.Fatalf("amd64 dengan AVX2: add backend = %v, want SIMD", got)
	}

	// arm64 dengan ASIMD → SIMD dipilih.
	sel3 := NewKernelSelector(BackendPreference{compute.BackendSIMD, compute.BackendReference})
	sel3.cpuFeatures = compute.CPUFeatures{Architecture: "arm64", Initialized: true, ASIMD: true}
	plan3, err := LowerGraph(large, sel3, 1)
	if err != nil {
		t.Fatal(err)
	}
	if got := addStepBackendForCPUFeatureTest(t, plan3); got != compute.BackendSIMD {
		t.Fatalf("arm64 dengan ASIMD: add backend = %v, want SIMD", got)
	}

	// arm64 tanpa ASIMD → Reference.
	sel4 := NewKernelSelector(BackendPreference{compute.BackendSIMD, compute.BackendReference})
	sel4.cpuFeatures = compute.CPUFeatures{Architecture: "arm64", Initialized: false, ASIMD: false}
	plan4, err := LowerGraph(large, sel4, 1)
	if err != nil {
		t.Fatal(err)
	}
	if got := addStepBackendForCPUFeatureTest(t, plan4); got != compute.BackendReference {
		t.Fatalf("arm64 tanpa ASIMD: add backend = %v, want Reference", got)
	}
}
