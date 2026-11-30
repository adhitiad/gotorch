package gpu_test

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/gpu"
)

func testConfig() gpu.Config {
	config := gpu.DefaultConfig()
	config.Enabled = true
	config.Device = accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"}
	return config
}

func TestDefaultConfigIsDisabledAndBounded(t *testing.T) {
	config := gpu.DefaultConfig()
	if config.Enabled {
		t.Fatal("default config must not enable discovery")
	}
	if err := config.Validate(); err != nil {
		t.Fatalf("default config validation: %v", err)
	}
	if err := testConfig().Validate(); err != nil {
		t.Fatalf("explicit enabled config validation: %v", err)
	}
}

func TestConfigRejectsInvalidInputs(t *testing.T) {
	zero := gpu.Config{}
	if err := zero.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero config error = %v", err)
	}

	wrongKind := testConfig()
	wrongKind.Device = gpu.HostDevice
	if err := wrongKind.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("wrong device kind error = %v", err)
	}

	badFallback := testConfig()
	badFallback.Transfer.Fallback = accelerator.Fallback(9)
	if err := badFallback.Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("bad fallback error = %v", err)
	}
}
