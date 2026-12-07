package opencl

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
)

func TestProbeToDescriptorContract(t *testing.T) {
	devs, err := DiscoverProbed(context.Background())
	if err != nil {
		t.Fatalf("DiscoverProbed: %v", err)
	}
	for i, d := range devs {
		if d.Info.Name == "" {
			t.Fatalf("device[%d] has empty probed name", i)
		}
		// Contract: probed runtime device maps to an explicit GPU descriptor.
		if d.Descriptor.Device.Kind != accelerator.DeviceKindGPU {
			t.Fatalf("device[%d] kind=%v want gpu", i, d.Descriptor.Device.Kind)
		}
		if err := d.Descriptor.Device.Validate(); err != nil {
			t.Fatalf("device[%d] id invalid: %v", i, err)
		}
		if got, want := d.Descriptor.Capabilities, accelerator.Capabilities(0); got != want {
			t.Fatalf("device[%d] capabilities=%v want %v (probing is not execution)", i, got, want)
		}
		if d.Capabilities != d.Descriptor.Capabilities {
			t.Fatalf("device[%d] mirrored capabilities mismatch", i)
		}
		if err := d.Descriptor.Validate(); err != nil {
			t.Fatalf("device[%d] descriptor invalid: %v", i, err)
		}
	}
}

func TestSanitizeDeviceIDContract(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{"gfx90c", "gfx90c"},
		{"AMD Radeon/HD", "AMD-Radeon-HD"},
		{"  spaced name  ", "spaced-name"},
		{"", "opencl:unknown"},
		{"***", "opencl:unknown"},
	}
	for _, tc := range cases {
		if got := sanitizeDeviceID(tc.in); got != tc.want {
			t.Fatalf("sanitizeDeviceID(%q)=%q want %q", tc.in, got, tc.want)
		}
	}
}
