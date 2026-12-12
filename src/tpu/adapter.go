//go:build gotorch_tpu

// Package tpu implements the opt-in TPU adapter prototype.
// It provides a reference TPU AdapterProvider for the accelerator.AdapterRegistry.
// When the TPU SDK is absent, Discover returns an empty slice (not an error).
package tpu

import (
	"context"
	"fmt"
	"reflect"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/platform"
)

// TPUAdapter implements accelerator.AdapterProvider for the opt-in TPU reference path.
// It does not probe hardware, load a vendor SDK, or allocate device memory.
// When the TPU SDK is absent, Discover returns an empty slice (not an error).
type TPUAdapter struct{}

// NewTPUAdapter creates the TPU reference adapter. Only available with the
// gotorch_tpu build tag.
func NewTPUAdapter() *TPUAdapter { return &TPUAdapter{} }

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

// Discover returns a static list of reference TPU devices.
// In a real implementation this would query the TPU runtime.
// If no TPU runtime is present, it returns an empty slice instead of an error.
func (a *TPUAdapter) Discover(ctx context.Context) ([]accelerator.AdapterDescriptor, error) {
	if isNilContext(ctx) {
		return nil, fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// Reference TPU devices for testing without hardware.
	// These are declared, not discovered from a live runtime.
	return []accelerator.AdapterDescriptor{
		{
			Device: accelerator.Device{
				Kind: accelerator.DeviceKindTPU,
				ID:   "tpu:0",
			},
			Capabilities: mustNewCapabilities(
				accelerator.AdapterCapFP16,
				accelerator.AdapterCapBF16,
				accelerator.AdapterCapInt8,
				accelerator.AdapterCapMatrixMultiply,
				accelerator.AdapterCapSparseMatMul,
				accelerator.AdapterCapEmbeddingLookup,
				accelerator.AdapterCapDynamicShapes,
			),
			RuntimeVersion: "tpu-v2",
			DriverVersion:  "ref-1.0",
			MaxBatchSize:   256,
			MaxMemoryBytes: 16 << 30, // 16 GiB reference
		},
		{
			Device: accelerator.Device{
				Kind: accelerator.DeviceKindTPU,
				ID:   "tpu:1",
			},
			Capabilities: mustNewCapabilities(
				accelerator.AdapterCapFP16,
				accelerator.AdapterCapBF16,
				accelerator.AdapterCapInt8,
				accelerator.AdapterCapMatrixMultiply,
				accelerator.AdapterCapSparseMatMul,
				accelerator.AdapterCapEmbeddingLookup,
			),
			RuntimeVersion: "tpu-v2",
			DriverVersion:  "ref-1.0",
			MaxBatchSize:   128,
			MaxMemoryBytes: 8 << 30, // 8 GiB reference
		},
	}, nil
}

// TPURegistration returns the TPU adapter registration for explicit registry
// registration. Callers must register this manually if they want TPU discovery.
func TPURegistration() accelerator.AdapterRegistration {
	return accelerator.AdapterRegistration{
		Name:     "tpu-reference",
		BuildTag: accelerator.AdapterBuildTag("gotorch_tpu"),
		Kind:     accelerator.AdapterKindTPU,
		Targets:  []platform.Target{{OS: "linux", Arch: "amd64"}},
		Provider: NewTPUAdapter(),
		Capabilities: mustNewCapabilities(
			accelerator.AdapterCapFP16,
			accelerator.AdapterCapBF16,
			accelerator.AdapterCapInt8,
			accelerator.AdapterCapMatrixMultiply,
			accelerator.AdapterCapSparseMatMul,
			accelerator.AdapterCapEmbeddingLookup,
			accelerator.AdapterCapDynamicShapes,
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
				Operator:  "sum",
				DType:     dtype.Float32,
				Status:    accelerator.CoverageExperimental,
				Tolerance: accelerator.Tolerance{Absolute: 2e-5, Relative: 2e-5},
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
