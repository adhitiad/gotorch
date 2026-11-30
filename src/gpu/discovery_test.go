//go:build !gotorch_gpu

package gpu_test

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/gpu"
	"github.com/adhitiad/gotorch/src/platform"
)

func TestDiscoverWithoutBuildTagIsEmpty(t *testing.T) {
	result, err := gpu.Discover(context.Background(), testConfig())
	if err != nil {
		t.Fatal(err)
	}
	if result.Runtime != platform.Current() {
		t.Fatalf("runtime = %v, want %v", result.Runtime, platform.Current())
	}
	if len(result.Backends) != 0 {
		t.Fatalf("backends = %d, want 0", len(result.Backends))
	}
}

func TestSelectorWithoutBuildTagIsEmptyAndExplicit(t *testing.T) {
	selector, err := gpu.NewSelector(context.Background(), testConfig())
	if err != nil {
		t.Fatal(err)
	}
	if len(selector.Devices()) != 0 {
		t.Fatalf("devices = %v, want empty", selector.Devices())
	}
	request := accelerator.Request{Device: testConfig().Device}
	if _, err := gpu.Select(context.Background(), testConfig(), request); !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("GPU selection without opt-in must fail: %v", err)
	}
	cpu := accelerator.Request{Device: gpu.HostDevice}
	if _, err := gpu.Select(context.Background(), testConfig(), cpu); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("CPU selection must be rejected explicitly: %v", err)
	}
}
