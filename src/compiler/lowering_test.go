package compiler

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// lowerTestGraph builds add -> relu -> output, with no inferred metadata yet.
func lowerTestGraph(t *testing.T) (g *Graph, add, relu, out *Node) {
	t.Helper()
	g = NewGraph("lower-test")
	a, err := g.AddValue(dtype.Float32, []int64{2, 2})
	if err != nil {
		t.Fatalf("AddValue a: %v", err)
	}
	b, err := g.AddValue(dtype.Float32, []int64{2, 2})
	if err != nil {
		t.Fatalf("AddValue b: %v", err)
	}
	add, err = g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	relu, err = g.AddNode(OpRelu, add.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode relu: %v", err)
	}
	out, err = g.AddNode(OpOutput, relu.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	return g, add, relu, out
}

func TestLowerGraphInfersAndPlans(t *testing.T) {
	g, add, relu, out := lowerTestGraph(t)
	plan, err := LowerGraph(g, nil, 0)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	if add.Outputs[0].DType != dtype.Float32 || len(add.Outputs[0].Shape) != 2 {
		t.Fatalf("LowerGraph did not commit inferred metadata: dtype=%v shape=%v", add.Outputs[0].DType, add.Outputs[0].Shape)
	}
	if plan.GraphID() != g.GraphID() || plan.GraphID() == 0 {
		t.Fatalf("plan.GraphID() = %d, want %d", plan.GraphID(), g.GraphID())
	}
	if plan.MaxWorkers() != 1 {
		t.Fatalf("MaxWorkers() = %d, want normalized 1", plan.MaxWorkers())
	}

	steps := plan.Steps()
	if len(steps) != 3 {
		t.Fatalf("steps = %d, want 3", len(steps))
	}
	wantOps := []OpType{OpAdd, OpRelu, OpOutput}
	wantIDs := []NodeID{add.ID, relu.ID, out.ID}
	for i, step := range steps {
		if step.ID != wantIDs[i] || step.Op != wantOps[i] {
			t.Fatalf("step %d = (%d, %s), want (%d, %s)", i, step.ID, step.Op, wantIDs[i], wantOps[i])
		}
		if step.Backend != compute.BackendReference {
			t.Fatalf("step %d backend = %v, want Reference", i, step.Backend)
		}
		if step.Kernel.Operation != string(wantOps[i]) || step.Kernel.DType != dtype.Float32 || step.Kernel.Layout != tensor.LayoutContiguous {
			t.Fatalf("step %d kernel = %+v, want operation=%s dtype=Float32 contiguous", i, step.Kernel, wantOps[i])
		}
	}

	values := plan.Values()
	if len(values) != 3 {
		t.Fatalf("values = %d, want 3 produced values", len(values))
	}
	addInfo, ok := values[add.Outputs[0].ID]
	if !ok {
		t.Fatal("add output missing from plan values")
	}
	if addInfo.Producer != add.ID || addInfo.RefCount != 1 || addInfo.IsOutput {
		t.Fatalf("add output info = %+v, want producer=%d refcount=1 isOutput=false", addInfo, add.ID)
	}
	if len(addInfo.Consumers) != 1 || addInfo.Consumers[0] != relu.ID {
		t.Fatalf("add consumers = %v, want [%d]", addInfo.Consumers, relu.ID)
	}
	outInfo, ok := values[out.Outputs[0].ID]
	if !ok {
		t.Fatal("graph output missing from plan values")
	}
	if !outInfo.IsOutput || outInfo.RefCount != 0 {
		t.Fatalf("output info = %+v, want isOutput=true refcount=0", outInfo)
	}
}

func TestNewExecutionPlanRejectsUninferredGraph(t *testing.T) {
	g := NewGraph("uninferred")
	a, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatalf("AddValue a: %v", err)
	}
	b, err := g.AddValue(dtype.Float32, []int64{2})
	if err != nil {
		t.Fatalf("AddValue b: %v", err)
	}
	if _, err := g.AddNode(OpAdd, a, b); err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if _, err := NewExecutionPlan(g, nil, 1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("NewExecutionPlan error = %v, want ErrInvalidArgument", err)
	}
}

func TestKernelSelectorIsOpAware(t *testing.T) {
	cpu := accelerator.Device{Kind: accelerator.DeviceKindCPU, ID: "cpu:0"}
	simd := NewKernelSelector(BackendPreference{compute.BackendSIMD, compute.BackendReference})

	cases := []struct {
		name    string
		op      OpType
		dt      dtype.DType
		want    compute.BackendKind
		wantErr bool
	}{
		{"add-f32", OpAdd, dtype.Float32, compute.BackendSIMD, false},
		{"mul-f64", OpMul, dtype.Float64, compute.BackendSIMD, false},
		// TASK_48 menyelaraskan deklarasi coverage SIMD dengan kemampuan aktual,
		// sehingga relu sekarang terpilih sebagai SIMD (bukan fallback reference).
		{"relu-f32-simd", OpRelu, dtype.Float32, compute.BackendSIMD, false},
		{"add-i64-unsupported", OpAdd, dtype.Int64, compute.BackendInvalid, true},
		{"output-marker", OpOutput, dtype.Float32, compute.BackendReference, false},
		// T49.1 butir 2 mendeklarasikan coverage SIMD untuk fused_add_relu
		// (kontigu float32/float64), sehingga selector SIMD-first sekarang
		// memilih SIMD (sebelumnya fallback Reference).
		{"fused-op", OpType(FusedAddRelu), dtype.Float32, compute.BackendSIMD, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			spec := compute.KernelSpec{Operation: string(tc.op), DType: tc.dt, Layout: tensor.LayoutContiguous}
			got, err := simd.Select(spec, cpu)
			if tc.wantErr {
				if !errors.Is(err, errs.ErrUnsupportedBackend) {
					t.Fatalf("Select error = %v, want ErrUnsupportedBackend", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("Select: %v", err)
			}
			if got != tc.want {
				t.Fatalf("backend = %v, want %v", got, tc.want)
			}
		})
	}

	if _, err := simd.Select(compute.KernelSpec{Operation: "not_an_op_xyz", DType: dtype.Float32, Layout: tensor.LayoutContiguous}, cpu); !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("unknown op error = %v, want ErrUnsupportedBackend", err)
	}

	blas := NewKernelSelector(BackendPreference{compute.BackendBLAS, compute.BackendReference})
	matMulSpec := compute.KernelSpec{Operation: string(OpMatMul), DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	if got, err := blas.Select(matMulSpec, cpu); err != nil || got != compute.BackendBLAS {
		t.Fatalf("matmul backend = %v, err=%v; want BLAS", got, err)
	}
	addSpec := compute.KernelSpec{Operation: string(OpAdd), DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	if got, err := blas.Select(addSpec, cpu); err != nil || got != compute.BackendReference {
		t.Fatalf("add backend = %v, err=%v; want Reference", got, err)
	}

	empty := NewKernelSelector(BackendPreference{})
	if got, err := empty.Select(addSpec, cpu); err != nil || got != compute.BackendReference {
		t.Fatalf("empty preference backend = %v, err=%v; want Reference", got, err)
	}
}

func TestNewExecutionPlanUsesPreferredBackend(t *testing.T) {
	// Large enough for the SIMD concrete-invocation threshold (64 elements);
	// add is coverage-declared for SIMD, relu is not.
	g := NewGraph("preferred-backend")
	a, _ := g.AddValue(dtype.Float32, []int64{8, 8})
	b, _ := g.AddValue(dtype.Float32, []int64{8, 8})
	add, err := g.AddNode(OpAdd, a, b)
	if err != nil {
		t.Fatalf("AddNode add: %v", err)
	}
	relu, err := g.AddNode(OpRelu, add.Outputs[0])
	if err != nil {
		t.Fatalf("AddNode relu: %v", err)
	}
	if _, err := g.AddNode(OpOutput, relu.Outputs[0]); err != nil {
		t.Fatalf("AddNode output: %v", err)
	}
	selector := NewKernelSelector(BackendPreference{compute.BackendSIMD, compute.BackendReference})
	plan, err := LowerGraph(g, selector, 2)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	if plan.MaxWorkers() != 2 {
		t.Fatalf("MaxWorkers() = %d, want 2", plan.MaxWorkers())
	}
	steps := plan.Steps()
	if steps[0].Backend != compute.BackendSIMD {
		t.Fatalf("add step backend = %v, want SIMD (declared coverage, 64 elements)", steps[0].Backend)
	}
	if steps[1].Backend != compute.BackendSIMD {
		t.Fatalf("relu step backend = %v, want SIMD (declared coverage, 64 elements)", steps[1].Backend)
	}
	if steps[2].Backend != compute.BackendReference {
		t.Fatalf("output marker backend = %v, want Reference", steps[2].Backend)
	}
}

func TestExecutionPlanStepsAreDefensiveCopies(t *testing.T) {
	g, _, _, _ := lowerTestGraph(t)
	plan, err := LowerGraph(g, nil, 1)
	if err != nil {
		t.Fatalf("LowerGraph: %v", err)
	}
	steps := plan.Steps()
	if len(steps[0].Inputs) == 0 || len(steps[0].Outputs) == 0 {
		t.Fatal("first step has no inputs/outputs to mutate")
	}
	steps[0].Inputs[0] = 999999
	steps[0].Outputs[0] = 999999
	steps[0].Op = OpMul
	again := plan.Steps()
	if again[0].Inputs[0] == 999999 || again[0].Outputs[0] == 999999 || again[0].Op != OpAdd {
		t.Fatalf("plan mutated through Steps(): %+v", again[0])
	}
}
