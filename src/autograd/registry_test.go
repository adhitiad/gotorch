package autograd

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

func TestSupportRegistryMatchesBuiltinOperations(t *testing.T) {
	registry := make(map[string]OpSupport)
	for _, entry := range SupportRegistry() {
		if entry.Name == "" {
			t.Fatal("registry contains an empty operation name")
		}
		if _, exists := registry[entry.Name]; exists {
			t.Fatalf("registry contains duplicate operation %q", entry.Name)
		}
		registry[entry.Name] = entry
	}

	builtin := make(map[string]bool)
	for _, operation := range builtinOperations() {
		builtin[operation.Name] = true
		entry, ok := registry[operation.Name]
		if !ok {
			t.Errorf("built-in operation %q is missing from SupportRegistry", operation.Name)
			continue
		}
		if operation.Backward != nil && !entry.VJP {
			t.Errorf("operation %q has a backward rule but registry reports VJP=false", operation.Name)
		}
		if operation.Forward != nil && !entry.JVP {
			t.Errorf("operation %q has a forward rule but registry reports JVP=false", operation.Name)
		}
		if operation.Recompute != nil && !entry.Recompute {
			t.Errorf("operation %q has a recompute rule but registry reports Recompute=false", operation.Name)
		}
		if entry.VJP && operation.Backward == nil {
			t.Errorf("registry reports VJP=true for %q but the operation has no backward rule", operation.Name)
		}
		if entry.JVP && operation.Forward == nil {
			t.Errorf("registry reports JVP=true for %q but the operation has no forward rule", operation.Name)
		}
		if entry.Recompute && operation.Recompute == nil {
			t.Errorf("registry reports Recompute=true for %q but the operation has no recompute rule", operation.Name)
		}
		graphCapable := operation.GraphForward != nil && operation.GraphBackward != nil
		if entry.HigherOrder != graphCapable {
			t.Errorf("registry HigherOrder=%v for %q but graph rules present=%v", entry.HigherOrder, operation.Name, graphCapable)
		}
	}

	closure := map[string]bool{
		"sum_axis": true, "sum_axes": true, "mean_axis": true, "mean_axes": true,
		"concat": true, "stack": true, "split": true, "where": true,
		"gather": true, "scatter": true, "reshape": true, "view": true,
		"transpose": true, "cholesky": true, "eigen_values": true,
		"eigen_vectors": true, "least_squares": true, "lu_l": true, "lu_u": true,
		"qr_q": true, "qr_r": true, "svd_u": true, "svd_s": true, "svd_vt": true,
	}
	for name := range closure {
		entry, ok := registry[name]
		if !ok {
			t.Errorf("closure operation %q is missing from SupportRegistry", name)
			continue
		}
		if !entry.VJP || !entry.JVP || !entry.Recompute {
			t.Errorf("registry entry %q = %+v, want VJP/JVP/Recompute all true", name, entry)
		}
	}
	for name := range registry {
		if !builtin[name] && !closure[name] {
			t.Errorf("registry entry %q has no corresponding tape operation", name)
		}
	}
}

func TestSupportRegistryClosureOpsJVP(t *testing.T) {
	supported := make(map[string]OpSupport)
	for _, entry := range SupportRegistry() {
		supported[entry.Name] = entry
	}
	for _, name := range []string{"reshape", "view", "transpose"} {
		entry, ok := supported[name]
		if !ok {
			t.Fatalf("registry is missing closure operation %q", name)
		}
		if !entry.VJP || !entry.JVP || !entry.Recompute {
			t.Fatalf("registry entry %q = %+v, want VJP/JVP/Recompute all true", name, entry)
		}
	}

	tape := NewTape()
	defer tape.Close()
	value, err := tensor.From([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer value.Close()
	seed, err := tensor.From([]float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer seed.Close()
	input, err := tape.NewVariable(value, true)
	if err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name  string
		build func() (*Variable, error)
	}{
		{
			name: "reshape",
			build: func() (*Variable, error) {
				return tape.Reshape(input, 3, 2)
			},
		},
		{
			name: "view",
			build: func() (*Variable, error) {
				return tape.View(input, 3, 2)
			},
		},
		{
			name: "transpose",
			build: func() (*Variable, error) {
				return tape.Transpose(input, 1, 0)
			},
		},
		{
			name: "sum_axis",
			build: func() (*Variable, error) {
				return tape.SumAxis(input, 0, false)
			},
		},
		{
			name: "sum_axes",
			build: func() (*Variable, error) {
				return tape.SumAxes(input, []int{0, 1}, false)
			},
		},
		{
			name: "mean_axis",
			build: func() (*Variable, error) {
				return tape.MeanAxis(input, 0, false)
			},
		},
		{
			name: "mean_axes",
			build: func() (*Variable, error) {
				return tape.MeanAxes(input, []int{0, 1}, false)
			},
		},
	}
	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			output, err := testCase.build()
			if err != nil {
				t.Fatal(err)
			}
			tangent, err := tape.JVP(context.Background(), output, map[*Variable]*tensor.Tensor{input: seed})
			if err != nil {
				t.Fatalf("JVP for %q: %v", testCase.name, err)
			}
			_ = tangent.Close()
		})
	}
}
