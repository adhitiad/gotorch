package inference

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/tensor"
)

func computeArgument(t *testing.T, x *tensor.Tensor) compute.Argument {
	t.Helper()
	meta, err := x.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	storage, offset, err := x.Storage()
	if err != nil {
		t.Fatal(err)
	}
	return compute.Argument{Metadata: meta, Storage: storage, Offset: offset}
}

// TestServingPlanSelectedBackendDispatches memastikan backend hasil resolusi
// benar-benar dapat menjalankan kernel melalui compute.Run, bukan sekadar label.
func TestServingPlanSelectedBackendDispatches(t *testing.T) {
	backend := compute.NewReferenceCPUBackend()
	plan, err := ResolveServingPlan(ServingPlanRequest{
		Identity:     planIdentity(),
		Shapes:       [][]int64{{2, 2}},
		Operations:   []string{compute.OpAdd},
		WeightFormat: "f32",
		Policy:       BackendPolicy{Preferred: compute.BackendReference},
		Candidates:   []compute.Backend{backend},
	})
	if err != nil {
		t.Fatal(err)
	}
	if plan.Decision.Diagnostics.Class != ExecutionClassCPUReference {
		t.Fatalf("class = %q", plan.Decision.Diagnostics.Class)
	}
	x, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Close()
	y, err := tensor.From([]float32{10, 20, 30, 40}, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer y.Close()
	out, err := tensor.NewTensor(dtype.Float32, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	spec := compute.KernelSpec{Operation: compute.OpAdd, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	call := compute.Invocation{
		Inputs:  []compute.Argument{computeArgument(t, x), computeArgument(t, y)},
		Outputs: []compute.Argument{computeArgument(t, out)},
	}
	if err := compute.Run(context.Background(), plan.Backend, spec, call); err != nil {
		t.Fatalf("dispatch: %v", err)
	}
	got, err := tensor.Read[float32](out)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{11, 22, 33, 44}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("out[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}
