package opencl

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
)

func TestDiscoverProbedMapsDevices(t *testing.T) {
	devs, err := DiscoverProbed(context.Background())
	if err != nil {
		t.Fatalf("DiscoverProbed: %v", err)
	}
	seen := map[string]bool{}
	for i, d := range devs {
		if err := d.Descriptor.Validate(); err != nil {
			t.Fatalf("descriptor[%d] invalid: %v", i, err)
		}
		if d.Descriptor.Device.Kind != accelerator.DeviceKindGPU {
			t.Fatalf("descriptor[%d] kind=%v", i, d.Descriptor.Device.Kind)
		}
		if seen[d.Descriptor.Device.ID] {
			t.Fatalf("duplicate device id %q", d.Descriptor.Device.ID)
		}
		seen[d.Descriptor.Device.ID] = true
		// Discovery/probing does not imply execution capability.
		if d.Descriptor.Capabilities != 0 {
			t.Fatalf("descriptor[%d] unexpectedly advertises capabilities: %v", i, d.Descriptor.Capabilities)
		}
		_ = d.Info.Name
	}
}

func TestDiscoverProbedNilContext(t *testing.T) {
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if _, err := DiscoverProbed(nil); err == nil {
		t.Fatal("expected error")
	}
}
