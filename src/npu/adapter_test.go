//go:build gotorch_npu

package npu_test

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/npu"
)

func TestNPUAdapterBuildTagEnabled(t *testing.T) {
	adapter := npu.NewNPUAdapter()
	if adapter == nil {
		t.Fatal("NPUAdapter should not be nil with gotorch_npu build tag")
	}
}

func TestNPUAdapterDiscover(t *testing.T) {
	adapter := npu.NewNPUAdapter()
	if adapter == nil {
		t.Fatal("adapter is nil")
	}
	descriptors, err := adapter.Discover(context.Background())
	if err != nil {
		t.Fatalf("Discover: %v", err)
	}
	if len(descriptors) != 2 {
		t.Fatalf("expected 2 NPU descriptors, got %d", len(descriptors))
	}
	for i, d := range descriptors {
		if d.Device.Kind != accelerator.DeviceKindNPU {
			t.Errorf("descriptor %d: kind = %v, want NPU", i, d.Device.Kind)
		}
		if err := d.Validate(); err != nil {
			t.Errorf("descriptor %d validation failed: %v", i, err)
		}
		if d.RuntimeVersion == "" {
			t.Errorf("descriptor %d: missing RuntimeVersion", i)
		}
		if d.DriverVersion == "" {
			t.Errorf("descriptor %d: missing DriverVersion", i)
		}
		if d.MaxBatchSize <= 0 {
			t.Errorf("descriptor %d: MaxBatchSize = %d", i, d.MaxBatchSize)
		}
		if d.MaxMemoryBytes <= 0 {
			t.Errorf("descriptor %d: MaxMemoryBytes = %d", i, d.MaxMemoryBytes)
		}
	}
}

func TestNPUAdapterDiscoverContextCancellation(t *testing.T) {
	adapter := npu.NewNPUAdapter()
	if adapter == nil {
		t.Fatal("adapter is nil")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := adapter.Discover(ctx)
	if err != context.Canceled {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
}

func TestNPURegistration(t *testing.T) {
	reg := npu.NPURegistration()
	if reg.Name != "npu-reference" {
		t.Fatalf("name = %q", reg.Name)
	}
	if reg.BuildTag.String() != "gotorch_npu" {
		t.Fatalf("build tag = %q", reg.BuildTag)
	}
	if reg.Kind != accelerator.AdapterKindNPU {
		t.Fatalf("kind = %v", reg.Kind)
	}
	if len(reg.Targets) != 1 {
		t.Fatalf("targets = %v", reg.Targets)
	}
	if reg.Provider == nil {
		t.Fatal("provider is nil")
	}
	if !reg.Capabilities.Valid() {
		t.Fatal("capabilities invalid")
	}
	if err := reg.Validate(); err != nil {
		t.Fatalf("registration validation failed: %v", err)
	}
}

func TestNPURegistrationCapabilities(t *testing.T) {
	reg := npu.NPURegistration()
	required, _ := accelerator.NewAdapterCapabilities(
		accelerator.AdapterCapFP16,
		accelerator.AdapterCapInt8,
		accelerator.AdapterCapInt4,
		accelerator.AdapterCapNeuralNetwork,
	)
	if !reg.Capabilities.Contains(required) {
		t.Fatal("registration missing required capabilities")
	}
}
