//go:build gotorch_gpu

package gpu_test

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/gpu"
)

func TestDiscoverWithBuildTagReturnsConfiguredDevice(t *testing.T) {
	config := testConfig()
	result, err := gpu.Discover(context.Background(), config)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Backends) != 1 {
		t.Fatalf("backends = %d, want 1", len(result.Backends))
	}
	backend := result.Backends[0]
	if backend.Name != gpu.BackendName || backend.BuildTag != gpu.BuildTag {
		t.Fatalf("backend = %s/%s", backend.Name, backend.BuildTag)
	}
	if len(backend.Devices) != 1 || !backend.Devices[0].Device.Equal(config.Device) {
		t.Fatalf("devices = %+v", backend.Devices)
	}
}

func TestSelectWithBuildTagIsExplicit(t *testing.T) {
	config := testConfig()
	capabilities, err := accelerator.NewCapabilities(accelerator.CapabilityFP16)
	if err != nil {
		t.Fatal(err)
	}
	config.Capabilities = capabilities

	descriptor, err := gpu.Select(context.Background(), config, accelerator.Request{
		Device:   config.Device,
		Required: capabilities,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !descriptor.Device.Equal(config.Device) {
		t.Fatalf("selected device = %s", descriptor.Device)
	}

	missing, err := accelerator.NewCapabilities(accelerator.CapabilityTensorCore)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := gpu.Select(context.Background(), config, accelerator.Request{
		Device:   config.Device,
		Required: missing,
	}); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("missing capability error = %v", err)
	}

	other := accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:1"}
	if _, err := gpu.Select(context.Background(), config, accelerator.Request{Device: other}); !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("unregistered device error = %v", err)
	}
}

func TestDisabledConfigStaysEmptyWithBuildTag(t *testing.T) {
	result, err := gpu.Discover(context.Background(), gpu.DefaultConfig())
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Backends) != 0 {
		t.Fatalf("disabled config returned %d backends", len(result.Backends))
	}
	if _, err := gpu.NewTransferer(context.Background(), gpu.DefaultConfig()); !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("disabled transferer error = %v", err)
	}
}
