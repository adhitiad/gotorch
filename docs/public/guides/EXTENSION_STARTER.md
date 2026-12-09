# Extension starter template

This is the minimal compile-time extension pattern. Extensions are trusted in-process Go code; untrusted third-party code must not be loaded in-process (see [ADR-0019](../adr/0019-extension-process-isolation.md)).

## 1. Descriptor and policy

```go
type demoExtension struct{}

func (demoExtension) Descriptor() extension.Descriptor {
	return extension.Descriptor{
		Name:         "demo",
		Version:      "0.2.5",
		APIVersion:   extension.APIVersion,
		Capabilities: []extension.Capability{extension.CapabilityOperator},
		Description:  "Demo custom operator extension",
		License:      "MIT",
		// Permissions: []extension.Permission{extension.PermissionNetwork}, // only when policy allows
	}
}
```

Register with load policy:

```go
reg := extension.NewRegistry()
policy := extension.LoadPolicy{AllowedLicenses: []string{"MIT"}}
if err := reg.RegisterWithPolicy(demoExtension{}, policy); err != nil {
	return err
}
```

## 2. Custom operator (Experimental)

```go
type scaleOperator struct{}

func (scaleOperator) OperatorDescriptor() extension.OperatorDescriptor {
	return extension.OperatorDescriptor{
		Name:     "demo.scale", // must be namespaced under extension name
		Version:  "0.2.5",
		Description: "Identity-shape scale operator",
		Inputs:   1,
		Outputs:  1,
		DTypes:   []dtype.DType{dtype.Float32},
		Backends: []compute.BackendKind{compute.BackendReference}, // reference required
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
```

Register and run lifecycle:

```go
ops := extension.NewOperatorRegistry()
if err := ops.RegisterOperator(demoExtension{}, scaleOperator{}); err != nil { return err }
if err := ops.Init(ctx); err != nil { return err }
defer ops.Close(ctx)
```

## 3. Conformance and process boundary

```go
report := extension.RunConformance(demoExtension{})
if !report.Passed { /* inspect report.Checks */ }
```

For untrusted third-party metadata exchange, do not load code in-process. Use the process boundary:

```go
runner := extension.ExecRunner{Path: "/path/to/extension-helper", Timeout: 5 * time.Second}
descriptor, err := extension.DescribeProcess(ctx, runner)
report, err := extension.ConformanceProcess(ctx, runner)
```

## Notes

- `Infer` must be pure (no I/O, no payload allocation). Mismatches fail registration.
- Kernel binding uses `compute.Registry`; the extension registry does not execute kernels.
- `ProcessIsolation` is `false` in `CurrentCompatibility()`; OS sandboxing is not provided.
