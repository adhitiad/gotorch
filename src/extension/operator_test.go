package extension

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
)

type testOperator struct {
	descriptor OperatorDescriptor
	infer      func([]TensorType) ([]TensorType, error)
}

func (o *testOperator) OperatorDescriptor() OperatorDescriptor { return o.descriptor }

func (o *testOperator) Infer(inputs []TensorType) ([]TensorType, error) {
	if o.infer != nil {
		return o.infer(inputs)
	}
	return cloneTensorTypes(inputs), nil
}

type operatorTestExtension struct {
	descriptor Descriptor
	operators  []Operator
}

func (e operatorTestExtension) Descriptor() Descriptor { return e.descriptor }
func (e operatorTestExtension) Operators() []Operator  { return e.operators }

func validOperatorDescriptor() OperatorDescriptor {
	return OperatorDescriptor{
		Name:        "demo.scale",
		Version:     "1.0.0",
		Description: "scale a tensor",
		Inputs:      1,
		Outputs:     1,
		DTypes:      []dtype.DType{dtype.Float32, dtype.Float64},
		Backends:    []compute.BackendKind{compute.BackendReference, compute.BackendSIMD},
		Examples: []OperatorExample{{
			Name:    "scale-f32",
			Inputs:  []TensorType{{DType: dtype.Float32, Dims: []int64{2, 3}}},
			Outputs: []TensorType{{DType: dtype.Float32, Dims: []int64{2, 3}}},
		}},
	}
}

func operatorExtensionFor(ops ...Operator) operatorTestExtension {
	return operatorTestExtension{
		descriptor: Descriptor{
			Name:         "demo",
			Version:      "1.0.0",
			APIVersion:   APIVersion,
			Capabilities: []Capability{CapabilityOperator},
			Description:  "demo operator extension",
		},
		operators: ops,
	}
}

type fakeOperatorBackend struct {
	name string
	kind compute.BackendKind
}

func (b fakeOperatorBackend) Name() string                                         { return b.name }
func (b fakeOperatorBackend) Kind() compute.BackendKind                            { return b.kind }
func (b fakeOperatorBackend) Supports(compute.KernelSpec, compute.Invocation) bool { return true }
func (b fakeOperatorBackend) Execute(context.Context, compute.KernelSpec, compute.Invocation) error {
	return nil
}

func TestOperatorRegistryRegisterAndInfer(t *testing.T) {
	registry := NewOperatorRegistry()
	extension := operatorExtensionFor(&testOperator{descriptor: validOperatorDescriptor()})
	if err := registry.RegisterOperator(extension, extension.operators[0]); err != nil {
		t.Fatalf("RegisterOperator: %v", err)
	}
	descriptors := registry.OperatorDescriptors()
	if len(descriptors) != 1 || descriptors[0].Name != "demo.scale" {
		t.Fatalf("descriptors = %+v", descriptors)
	}
	descriptors[0].DTypes[0] = dtype.Int32
	if again := registry.OperatorDescriptors(); again[0].DTypes[0] != dtype.Float32 {
		t.Fatalf("descriptor returned an aliased slice: %+v", again)
	}

	outputs, err := registry.InferOperator("demo.scale", []TensorType{{DType: dtype.Float64, Dims: []int64{4}}})
	if err != nil {
		t.Fatalf("InferOperator: %v", err)
	}
	if len(outputs) != 1 || outputs[0].DType != dtype.Float64 || !outputs[0].Equal(TensorType{DType: dtype.Float64, Dims: []int64{4}}) {
		t.Fatalf("outputs = %+v", outputs)
	}
	if _, err := registry.InferOperator("demo.scale", nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("arity error = %v, want ErrInvalidArgument", err)
	}
	if _, err := registry.InferOperator("demo.scale", []TensorType{{DType: dtype.Int32, Dims: []int64{4}}}); !errors.Is(err, errs.ErrUnsupportedDType) {
		t.Fatalf("dtype error = %v, want ErrUnsupportedDType", err)
	}
	if _, err := registry.InferOperator("missing.op", nil); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("unknown error = %v, want ErrUnsupportedOperation", err)
	}
}

func TestOperatorDescriptorValidation(t *testing.T) {
	cases := []struct {
		name   string
		change func(*OperatorDescriptor)
		want   error
	}{
		{"valid", func(*OperatorDescriptor) {}, nil},
		{"no namespace", func(d *OperatorDescriptor) { d.Name = "scale" }, errs.ErrInvalidArgument},
		{"bad namespace", func(d *OperatorDescriptor) { d.Name = "Demo.scale" }, errs.ErrInvalidArgument},
		{"bad local name", func(d *OperatorDescriptor) { d.Name = "demo.Scale" }, errs.ErrInvalidArgument},
		{"bad version", func(d *OperatorDescriptor) { d.Version = "latest" }, errs.ErrInvalidArgument},
		{"empty description", func(d *OperatorDescriptor) { d.Description = "" }, errs.ErrInvalidArgument},
		{"zero inputs", func(d *OperatorDescriptor) { d.Inputs = 0 }, errs.ErrInvalidArgument},
		{"too many outputs", func(d *OperatorDescriptor) { d.Outputs = MaxOperatorOutputs + 1 }, errs.ErrInvalidArgument},
		{"no dtypes", func(d *OperatorDescriptor) { d.DTypes = nil }, errs.ErrInvalidArgument},
		{"invalid dtype", func(d *OperatorDescriptor) { d.DTypes[0] = dtype.DType(200) }, errs.ErrUnsupportedDType},
		{"duplicate dtype", func(d *OperatorDescriptor) { d.DTypes[1] = d.DTypes[0] }, errs.ErrInvalidArgument},
		{"no backends", func(d *OperatorDescriptor) { d.Backends = nil }, errs.ErrInvalidArgument},
		{"missing reference", func(d *OperatorDescriptor) { d.Backends = []compute.BackendKind{compute.BackendSIMD} }, errs.ErrInvalidArgument},
		{"invalid backend", func(d *OperatorDescriptor) { d.Backends[0] = compute.BackendKind(99) }, errs.ErrUnsupportedBackend},
		{"no examples", func(d *OperatorDescriptor) { d.Examples = nil }, errs.ErrInvalidArgument},
		{"example arity", func(d *OperatorDescriptor) { d.Examples[0].Inputs = nil }, errs.ErrInvalidArgument},
		{"example dtype", func(d *OperatorDescriptor) { d.Examples[0].Outputs[0].DType = dtype.Int32 }, errs.ErrUnsupportedDType},
		{"example duplicate", func(d *OperatorDescriptor) { d.Examples = append(d.Examples, d.Examples[0]) }, errs.ErrInvalidArgument},
		{"negative dim", func(d *OperatorDescriptor) { d.Examples[0].Inputs[0].Dims = []int64{-1} }, errs.ErrInvalidShape},
		{"rank", func(d *OperatorDescriptor) {
			d.Examples[0].Inputs[0].Dims = make([]int64, MaxOperatorRank+1)
		}, errs.ErrInvalidShape},
	}
	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			descriptor := validOperatorDescriptor()
			testCase.change(&descriptor)
			err := descriptor.Validate()
			if testCase.want == nil {
				if err != nil {
					t.Fatalf("Validate: %v", err)
				}
				return
			}
			if !errors.Is(err, testCase.want) {
				t.Fatalf("Validate error = %v, want %v", err, testCase.want)
			}
		})
	}
}

func TestOperatorRegistryRejectsInvalidExtensions(t *testing.T) {
	operator := &testOperator{descriptor: validOperatorDescriptor()}
	if err := NewOperatorRegistry().RegisterOperator(nil, operator); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil extension error = %v", err)
	}
	if err := NewOperatorRegistry().RegisterOperator(operatorExtensionFor(operator), nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil operator error = %v", err)
	}

	otherName := operatorExtensionFor(operator)
	otherName.descriptor.Name = "other"
	if err := NewOperatorRegistry().RegisterOperator(otherName, operator); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("namespace error = %v", err)
	}

	noCapability := operatorExtensionFor(operator)
	noCapability.descriptor.Capabilities = []Capability{CapabilityDiagnostics}
	if err := NewOperatorRegistry().RegisterOperator(noCapability, operator); !errors.Is(err, ErrCapabilityNotDeclared) {
		t.Fatalf("capability error = %v", err)
	}
}

func TestOperatorRegistryRejectsInferenceMismatch(t *testing.T) {
	cases := []struct {
		name  string
		infer func([]TensorType) ([]TensorType, error)
	}{
		{"wrong shape", func([]TensorType) ([]TensorType, error) {
			return []TensorType{{DType: dtype.Float32, Dims: []int64{6}}}, nil
		}},
		{"wrong dtype", func([]TensorType) ([]TensorType, error) {
			return []TensorType{{DType: dtype.Float64, Dims: []int64{2, 3}}}, nil
		}},
		{"wrong arity", func([]TensorType) ([]TensorType, error) {
			return nil, nil
		}},
		{"hook error", func([]TensorType) ([]TensorType, error) {
			return nil, errors.New("inference exploded")
		}},
		{"panic", func([]TensorType) ([]TensorType, error) {
			panic("inference panic")
		}},
	}
	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			registry := NewOperatorRegistry()
			extension := operatorExtensionFor(&testOperator{descriptor: validOperatorDescriptor(), infer: testCase.infer})
			err := registry.RegisterOperator(extension, extension.operators[0])
			if !errors.Is(err, ErrOperatorConformance) {
				t.Fatalf("error = %v, want ErrOperatorConformance", err)
			}
			if testCase.name == "hook error" && !errors.Is(err, ErrOperatorInference) {
				t.Fatalf("error = %v, want ErrOperatorInference", err)
			}
			if descriptors := registry.OperatorDescriptors(); len(descriptors) != 0 {
				t.Fatalf("failed registration stored %+v", descriptors)
			}
		})
	}
}

func TestOperatorRegistryDuplicateAndLimit(t *testing.T) {
	registry := NewOperatorRegistry()
	descriptor := validOperatorDescriptor()
	extension := operatorExtensionFor(&testOperator{descriptor: descriptor})
	if err := registry.RegisterOperator(extension, extension.operators[0]); err != nil {
		t.Fatal(err)
	}
	if err := registry.RegisterOperator(extension, extension.operators[0]); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("duplicate error = %v", err)
	}

	limited := NewOperatorRegistry()
	for i := 0; i < MaxOperators; i++ {
		operatorDescriptor := validOperatorDescriptor()
		operatorDescriptor.Name = fmt.Sprintf("demo.op%03d", i)
		extension := operatorExtensionFor(&testOperator{descriptor: operatorDescriptor})
		if err := limited.RegisterOperator(extension, extension.operators[0]); err != nil {
			t.Fatalf("register %d: %v", i, err)
		}
	}
	overflow := validOperatorDescriptor()
	overflow.Name = "demo.overflow"
	extension = operatorExtensionFor(&testOperator{descriptor: overflow})
	if err := limited.RegisterOperator(extension, extension.operators[0]); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("limit error = %v", err)
	}
}

func TestOperatorRegistryRegisterKernel(t *testing.T) {
	registry := NewOperatorRegistry()
	extension := operatorExtensionFor(&testOperator{descriptor: validOperatorDescriptor()})
	if err := registry.RegisterOperator(extension, extension.operators[0]); err != nil {
		t.Fatal(err)
	}
	identity := compute.KernelIdentity{Name: "demo-reference", Version: 1, Backend: compute.BackendReference, Precedence: compute.KernelPrecedenceReference}
	backend := fakeOperatorBackend{name: identity.Name, kind: identity.Backend}
	if err := registry.RegisterKernel("demo.scale", identity, backend); err != nil {
		t.Fatalf("RegisterKernel: %v", err)
	}
	kernels := registry.Kernels("demo.scale")
	if len(kernels) != 1 || kernels[0].Name != identity.Name {
		t.Fatalf("kernels = %+v", kernels)
	}
	if err := registry.RegisterKernel("demo.scale", identity, backend); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("duplicate kernel error = %v", err)
	}

	unknown := compute.KernelIdentity{Name: "other", Version: 1, Backend: compute.BackendReference}
	if err := registry.RegisterKernel("missing.op", unknown, fakeOperatorBackend{name: "other", kind: compute.BackendReference}); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("unknown operator error = %v", err)
	}
	blas := compute.KernelIdentity{Name: "demo-blas", Version: 1, Backend: compute.BackendBLAS}
	if err := registry.RegisterKernel("demo.scale", blas, fakeOperatorBackend{name: "demo-blas", kind: compute.BackendBLAS}); !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("backend kind error = %v", err)
	}
}

func TestOperatorRegistryRejectsNil(t *testing.T) {
	var registry *OperatorRegistry
	if err := registry.RegisterOperator(operatorExtensionFor(), &testOperator{}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil RegisterOperator error = %v", err)
	}
	if _, err := registry.InferOperator("demo.scale", nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil InferOperator error = %v", err)
	}
	if err := registry.RegisterKernel("demo.scale", compute.KernelIdentity{}, nil); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil RegisterKernel error = %v", err)
	}
	if _, err := registry.Explain("demo.scale", compute.KernelSpec{}, compute.Invocation{}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil Explain error = %v", err)
	}
	if descriptors := registry.OperatorDescriptors(); descriptors != nil {
		t.Fatalf("nil descriptors = %+v", descriptors)
	}
	if kernels := registry.Kernels("demo.scale"); kernels != nil {
		t.Fatalf("nil kernels = %+v", kernels)
	}
}
