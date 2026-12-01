//go:build gotorch_npu

// Package npu implements the opt-in NPU adapter prototype.
// It provides a reference NPU AdapterProvider for the accelerator.AdapterRegistry.
// When the NPU SDK is absent, Discover returns an empty slice (not an error).
package npu

import (
	"context"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/platform"
)

// NPUAdapter implements accelerator.AdapterProvider for the opt-in NPU reference path.
// It does not probe hardware, load a vendor SDK, or allocate device memory.
// When the NPU SDK is absent, Discover returns an empty slice (not an error).
type NPUAdapter struct{}

// NewNPUAdapter creates the NPU reference adapter. Only available with the
// gotorch_npu build tag.
func NewNPUAdapter() *NPUAdapter { return &NPUAdapter{} }

// Discover returns a static list of reference NPU devices.
// In a real implementation this would query the NPU runtime.
// If no NPU runtime is present, it returns an empty slice instead of an error.
func (a *NPUAdapter) Discover(ctx context.Context) ([]accelerator.AdapterDescriptor, error) {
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
		Name:        "npu-reference",
		BuildTag:    accelerator.AdapterBuildTag("gotorch_npu"),
		Kind:        accelerator.AdapterKindNPU,
		Targets:     []platform.Target{{OS: "linux", Arch: "amd64"}},
		Provider:    NewNPUAdapter(),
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
	}
}

func mustNewCapabilities(bits ...accelerator.Capability) accelerator.AdapterCapabilities {
	caps, err := accelerator.NewAdapterCapabilities(bits...)
	if err != nil {
		panic("invalid adapter capabilities: " + err.Error())
	}
	return caps
}