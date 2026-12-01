//go:build gotorch_tpu

package tpu_test

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/tpu"
)

func TestTPUAdapterBuildTagEnabled(t *testing.T) {
	adapter := tpu.NewTPUAdapter()
	if adapter == nil {
		t.Fatal("TPUAdapter should not be nil with gotorch_tpu build tag")
	}
}

func TestTPUAdapterDiscover(t *testing.T) {
	adapter := tpu.NewTPUAdapter()
	if adapter == nil {
		t.Fatal("adapter is nil")
	}
	descriptors, err := adapter.Discover(context.Background())
	if err != nil {
		t.Fatalf("Discover: %v", err)
	}
	if len(descriptors) != 2 {
		t.Fatalf("expected 2 TPU descriptors, got %d", len(descriptors))
	}
	for i, d := range descriptors {
		if d.Device.Kind != accelerator.DeviceKindTPU {
			t.Errorf("descriptor %d: kind = %v, want TPU", i, d.Device.Kind)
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

func TestTPUAdapterDiscoverContextCancellation(t *testing.T) {
	adapter := tpu.NewTPUAdapter()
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

func TestTPURegistration(t *testing.T) {
	reg := tpu.TPURegistration()
	if reg.Name != "tpu-reference" {
		t.Fatalf("name = %q", reg.Name)
	}
	if reg.BuildTag.String() != "gotorch_tpu" {
		t.Fatalf("build tag = %q", reg.BuildTag)
	}
	if reg.Kind != accelerator.AdapterKindTPU {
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

func TestTPURegistrationCapabilites(t *testing.T) {
	reg := tpu.TPURegistration()
	required, _ := accelerator.NewAdapterCapabilities(
		accelerator.AdapterCapFP16,
		accelerator.AdapterCapBF16,
		accelerator.AdapterCapMatrixMultiply,
	)
	if !reg.Capabilities.Contains(required) {
		t.Fatal("registration missing required capabilities")
	}
}
