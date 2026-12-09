package inspect_test

import (
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/inspect"
	"github.com/adhitiad/gotorch/src/tensor"
)

func dispatchRequest(operation string, elementType dtype.DType, layout tensor.Layout) inspect.DispatchRequest {
	return inspect.DispatchRequest{Operation: operation, DType: elementType, Layout: layout}
}

func TestDispatchSupportedOperationSelectsReference(t *testing.T) {
	snapshot, err := inspect.Dispatch(inspect.DispatchConfig{
		Requests: []inspect.DispatchRequest{dispatchRequest(compute.OpAdd, dtype.Float32, tensor.LayoutContiguous)},
	})
	if err != nil {
		t.Fatalf("Dispatch: %v", err)
	}
	if len(snapshot.Probes) != 1 {
		t.Fatalf("probes = %d, want 1", len(snapshot.Probes))
	}
	probe := snapshot.Probes[0]
	if probe.Selected == "" {
		t.Fatalf("selection empty, want a selected backend")
	}
	if len(probe.Problems) != 0 {
		t.Fatalf("problems = %+v, want none", probe.Problems)
	}

	// The selected backend must be declared and eligible. The default CPU
	// registry differs by build configuration: SIMD and BLAS kernels are
	// optional, so a reference-only registry is valid.
	selectedFound := false
	for _, backend := range probe.Backends {
		if backend.Selected {
			selectedFound = true
			if !backend.Declared || !backend.Eligible {
				t.Fatalf("selected backend = %+v", backend)
			}
			if probe.SelectedKind != "simd" && probe.SelectedKind != "reference" && probe.SelectedKind != "blas" {
				t.Fatalf("unexpected selected kind %q", probe.SelectedKind)
			}
		}
	}
	if !selectedFound {
		t.Fatalf("no backend selected")
	}

	// Fallback means an earlier registered non-reference candidate was
	// skipped before reference was selected. Merely selecting reference
	// because no optimized kernel is registered is not a fallback.
	expectedFallback := false
	for _, backend := range probe.Backends {
		if backend.Selected {
			break
		}
		if backend.Kind != "reference" {
			expectedFallback = true
		}
	}
	if probe.Fallback != expectedFallback {
		t.Fatalf("fallback = %t, want %t based on registered candidates before selection", probe.Fallback, expectedFallback)
	}
	if probe.SelectedKind == "reference" && probe.Selected == "" {
		t.Fatal("reference selected kind has no selected backend name")
	}
}

func TestDispatchUnsupportedOperationProblem(t *testing.T) {
	snapshot, err := inspect.Dispatch(inspect.DispatchConfig{
		Requests: []inspect.DispatchRequest{dispatchRequest("does-not-exist", dtype.Float32, tensor.LayoutContiguous)},
	})
	if err != nil {
		t.Fatalf("Dispatch: %v", err)
	}
	probe := snapshot.Probes[0]
	if probe.Selected != "" {
		t.Fatalf("selected = %q, want empty", probe.Selected)
	}
	if len(probe.Problems) != 1 || probe.Problems[0].Code != inspect.ProblemUnsupportedOperation {
		t.Fatalf("problems = %+v, want %q", probe.Problems, inspect.ProblemUnsupportedOperation)
	}
	if len(snapshot.Problems) != 1 {
		t.Fatalf("snapshot problems = %+v, want aggregated probe problem", snapshot.Problems)
	}
}

func TestDispatchUnsupportedDTypeProblem(t *testing.T) {
	snapshot, err := inspect.Dispatch(inspect.DispatchConfig{
		Requests: []inspect.DispatchRequest{dispatchRequest(compute.OpAdd, dtype.Int32, tensor.LayoutContiguous)},
	})
	if err != nil {
		t.Fatalf("Dispatch: %v", err)
	}
	probe := snapshot.Probes[0]
	if len(probe.Problems) != 1 || probe.Problems[0].Code != inspect.ProblemUnsupportedDType {
		t.Fatalf("problems = %+v, want %q", probe.Problems, inspect.ProblemUnsupportedDType)
	}
}

func TestDispatchUnsupportedLayoutProblem(t *testing.T) {
	snapshot, err := inspect.Dispatch(inspect.DispatchConfig{
		Requests: []inspect.DispatchRequest{dispatchRequest(compute.OpAdd, dtype.Float32, tensor.LayoutStrided)},
	})
	if err != nil {
		t.Fatalf("Dispatch: %v", err)
	}
	probe := snapshot.Probes[0]
	if len(probe.Problems) != 1 || probe.Problems[0].Code != inspect.ProblemUnsupportedLayout {
		t.Fatalf("problems = %+v, want %q", probe.Problems, inspect.ProblemUnsupportedLayout)
	}
}

func TestDispatchIsDeterministic(t *testing.T) {
	config := inspect.DispatchConfig{Requests: []inspect.DispatchRequest{
		dispatchRequest(compute.OpMatMul, dtype.Float32, tensor.LayoutContiguous),
		dispatchRequest(compute.OpAdd, dtype.Float64, tensor.LayoutContiguous),
	}}
	first, err := inspect.Dispatch(config)
	if err != nil {
		t.Fatalf("Dispatch: %v", err)
	}
	second, err := inspect.Dispatch(config)
	if err != nil {
		t.Fatalf("Dispatch: %v", err)
	}
	if !reflect.DeepEqual(first, second) {
		t.Fatalf("dispatch snapshots differ:\nfirst  = %+v\nsecond = %+v", first, second)
	}
}

func TestDispatchValidation(t *testing.T) {
	validRequest := dispatchRequest(compute.OpAdd, dtype.Float32, tensor.LayoutContiguous)
	tooMany := make([]inspect.DispatchRequest, inspect.MaxDispatchProbes+1)
	for index := range tooMany {
		tooMany[index] = validRequest
	}
	cases := []struct {
		name   string
		config inspect.DispatchConfig
		want   error
	}{
		{"no requests", inspect.DispatchConfig{}, errs.ErrInvalidArgument},
		{"too many requests", inspect.DispatchConfig{Requests: tooMany}, errs.ErrInvalidArgument},
		{"empty operation", inspect.DispatchConfig{Requests: []inspect.DispatchRequest{
			dispatchRequest("", dtype.Float32, tensor.LayoutContiguous),
		}}, errs.ErrInvalidArgument},
		{"operation too long", inspect.DispatchConfig{Requests: []inspect.DispatchRequest{
			dispatchRequest(strings.Repeat("a", 129), dtype.Float32, tensor.LayoutContiguous),
		}}, errs.ErrInvalidArgument},
		{"operation control character", inspect.DispatchConfig{Requests: []inspect.DispatchRequest{
			dispatchRequest("add\nmul", dtype.Float32, tensor.LayoutContiguous),
		}}, errs.ErrInvalidArgument},
		{"invalid dtype", inspect.DispatchConfig{Requests: []inspect.DispatchRequest{
			dispatchRequest(compute.OpAdd, dtype.DType(200), tensor.LayoutContiguous),
		}}, errs.ErrUnsupportedDType},
		{"invalid layout", inspect.DispatchConfig{Requests: []inspect.DispatchRequest{
			dispatchRequest(compute.OpAdd, dtype.Float32, tensor.LayoutInvalid),
		}}, errs.ErrInvalidLayout},
		{"invalid preference", inspect.DispatchConfig{
			Requests:   []inspect.DispatchRequest{validRequest},
			Preference: compute.BackendKind(99),
		}, errs.ErrInvalidArgument},
	}
	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			if _, err := inspect.Dispatch(testCase.config); !errors.Is(err, testCase.want) {
				t.Fatalf("err = %v, want errors.Is %v", err, testCase.want)
			}
		})
	}
}
