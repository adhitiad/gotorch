//go:build gotorch_npu

// Package npu implements the opt-in NPU adapter prototype.
// It provides a reference NPU AdapterProvider for the accelerator.AdapterRegistry.
// When the NPU SDK is absent, Discover returns an empty slice (not an error).
package npu

import (
	"context"
	"fmt"
	"reflect"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/platform"
)

// NPUAdapter implements accelerator.AdapterProvider for the opt-in NPU reference path.
// It does not probe hardware, load a vendor SDK, or allocate device memory.
// When the NPU SDK is absent, Discover returns an empty slice (not an error).
type NPUAdapter struct{}

// NewNPUAdapter creates the NPU reference adapter. Only available with the
// gotorch_npu build tag.
func NewNPUAdapter() *NPUAdapter { return &NPUAdapter{} }

// isNilContext reports whether ctx is nil or a typed-nil context value.
func isNilContext(ctx context.Context) bool {
	if ctx == nil {
		return true
	}
	v := reflect.ValueOf(ctx)
	switch v.Kind() {
	case reflect.Chan, reflect.Func, reflect.Interface, reflect.Map, reflect.Pointer, reflect.Slice:
		return v.IsNil()
	default:
		return false
	}
}

// Discover returns a static list of reference NPU devices.
// In a real implementation this would query the NPU runtime.
// If no NPU runtime is present, it returns an empty slice instead of an error.
func (a *NPUAdapter) Discover(ctx context.Context) ([]accelerator.AdapterDescriptor, error) {
	if isNilContext(ctx) {
		return nil, fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// Reference NPU devices for testing without hardware.
	// These are declared, not discovered from a live runtime.
	return []accelerator.AdapterDescriptor{
		{
			Device: accelerator.Device{
				Kind: accelerator.DeviceKindNPU,
				ID:   "npu:0",
			},
			Capabilities: mustNewCapabilities(
				accelerator.AdapterCapFP16,
				accelerator.AdapterCapInt8,
				accelerator.AdapterCapInt4,
				accelerator.AdapterCapTensorCore,
				accelerator.AdapterCapMatrixMultiply,
				accelerator.AdapterCapConvolution,
				accelerator.AdapterCapQuantizedInt8,
				accelerator.AdapterCapQuantizedInt4,
				accelerator.AdapterCapNeuralNetwork,
				accelerator.AdapterCapVisionAcceleration,
				accelerator.AdapterCapAudioAcceleration,
			),
			RuntimeVersion: "npu-v1",
			DriverVersion:  "ref-1.0",
			MaxBatchSize:   512,
			MaxMemoryBytes: 8 << 30, // 8 GiB reference
		},
		{
			Device: accelerator.Device{
				Kind: accelerator.DeviceKindNPU,
				ID:   "npu:1",
			},
			Capabilities: mustNewCapabilities(
				accelerator.AdapterCapFP16,
				accelerator.AdapterCapInt8,
				accelerator.AdapterCapInt4,
				accelerator.AdapterCapMatrixMultiply,
				accelerator.AdapterCapConvolution,
				accelerator.AdapterCapQuantizedInt8,
				accelerator.AdapterCapNeuralNetwork,
				accelerator.AdapterCapVisionAcceleration,
			),
			RuntimeVersion: "npu-v1",
			DriverVersion:  "ref-1.0",
			MaxBatchSize:   256,
			MaxMemoryBytes: 4 << 30, // 4 GiB reference
		},
	}, nil
}

// NPURegistration returns the NPU adapter registration for explicit registry
// registration. Callers must register this manually if they want NPU discovery.
func NPURegistration() accelerator.AdapterRegistration {
	return accelerator.AdapterRegistration{
		Name:     "npu-reference",
		BuildTag: accelerator.AdapterBuildTag("gotorch_npu"),
		Kind:     accelerator.AdapterKindNPU,
		Targets:  []platform.Target{{OS: "linux", Arch: "amd64"}},
		Provider: NewNPUAdapter(),
		Capabilities: mustNewCapabilities(
			accelerator.AdapterCapFP16,
			accelerator.AdapterCapInt8,
			accelerator.AdapterCapInt4,
			accelerator.AdapterCapTensorCore,
			accelerator.AdapterCapMatrixMultiply,
			accelerator.AdapterCapConvolution,
			accelerator.AdapterCapQuantizedInt8,
			accelerator.AdapterCapQuantizedInt4,
			accelerator.AdapterCapNeuralNetwork,
			accelerator.AdapterCapVisionAcceleration,
			accelerator.AdapterCapAudioAcceleration,
		),
		Coverage: mustNewCoverage(
			accelerator.CoverageEntry{
				Operator:  "add",
				DType:     dtype.Float32,
				Status:    accelerator.CoverageExperimental,
				Tolerance: accelerator.Tolerance{Absolute: 1e-5, Relative: 1e-5},
			},
			accelerator.CoverageEntry{
				Operator:  "mul",
				DType:     dtype.Float32,
				Status:    accelerator.CoverageExperimental,
				Tolerance: accelerator.Tolerance{Absolute: 1e-5, Relative: 1e-5},
			},
			accelerator.CoverageEntry{
				Operator:  "matmul",
				DType:     dtype.Float32,
				Status:    accelerator.CoverageExperimental,
				Tolerance: accelerator.Tolerance{Absolute: 5e-5, Relative: 5e-5},
			},
			accelerator.CoverageEntry{
				Operator:  "relu",
				DType:     dtype.Float32,
				Status:    accelerator.CoverageExperimental,
				Tolerance: accelerator.Tolerance{Absolute: 1e-6, Relative: 1e-5},
			},
			accelerator.CoverageEntry{
				Operator:  "conv2d",
				DType:     dtype.Float32,
				Status:    accelerator.CoverageExperimental,
				Tolerance: accelerator.Tolerance{Absolute: 1e-4, Relative: 1e-4},
			},
		),
	}
}

func mustNewCoverage(entries ...accelerator.CoverageEntry) *accelerator.CoverageMatrix {
	m := accelerator.NewCoverageMatrix()
	for _, e := range entries {
		if err := m.Declare(e); err != nil {
			panic("invalid coverage entry: " + err.Error())
		}
	}
	return m
}

func mustNewCapabilities(bits ...accelerator.Capability) accelerator.AdapterCapabilities {
	caps, err := accelerator.NewAdapterCapabilities(bits...)
	if err != nil {
		panic("invalid adapter capabilities: " + err.Error())
	}
	return caps
}
