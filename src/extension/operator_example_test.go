package extension_test

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/extension"
)

type scaleOperator struct{}

func (scaleOperator) OperatorDescriptor() extension.OperatorDescriptor {
	return extension.OperatorDescriptor{
		Name:        "demo.scale",
		Version:     "1.0.0",
		Description: "Identity-shape scale operator (metadata example)",
		Inputs:      1,
		Outputs:     1,
		DTypes:      []dtype.DType{dtype.Float32},
		Backends:    []compute.BackendKind{compute.BackendReference},
		Examples: []extension.OperatorExample{{
			Name:    "f32-2x2",
			Inputs:  []extension.TensorType{{DType: dtype.Float32, Dims: []int64{2, 2}}},
			Outputs: []extension.TensorType{{DType: dtype.Float32, Dims: []int64{2, 2}}},
		}},
	}
}

func (scaleOperator) Infer(inputs []extension.TensorType) ([]extension.TensorType, error) {
	out := make([]extension.TensorType, len(inputs))
	copy(out, inputs)
	return out, nil
}

type demoExtension struct{}

func (demoExtension) Descriptor() extension.Descriptor {
	return extension.Descriptor{
		Name:         "demo",
		Version:      "1.0.0",
		APIVersion:   extension.APIVersion,
		Capabilities: []extension.Capability{extension.CapabilityOperator},
		Description:  "Demo custom operator extension",
		License:      "MIT",
	}
}
func (demoExtension) Operators() []extension.Operator { return []extension.Operator{scaleOperator{}} }

func ExampleOperatorRegistry() {
	reg := extension.NewRegistry()
	ext := demoExtension{}
	policy := extension.LoadPolicy{AllowedLicenses: []string{"MIT"}}
	if err := reg.RegisterWithPolicy(ext, policy); err != nil {
		panic(err)
	}
	ops := extension.NewOperatorRegistry()
	if err := ops.RegisterOperator(ext, scaleOperator{}); err != nil {
		panic(err)
	}
	if err := ops.Init(context.Background()); err != nil {
		panic(err)
	}
	defer ops.Close(context.Background())

	out, err := ops.InferOperator("demo.scale", []extension.TensorType{{DType: dtype.Float32, Dims: []int64{2, 2}}})
	if err != nil {
		panic(err)
	}
	report := extension.RunConformance(ext)
	fmt.Println(out[0].DType, out[0].Dims, report.Passed)
	// Output: float32 [2 2] true
}
