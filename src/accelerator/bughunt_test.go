package accelerator

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/platform"
)

// Bug hunt: AdapterRegistry.Discover harus menolak descriptor yang
// Device.Kind-nya tidak cocok dengan AdapterKind registrasi, sama
// seperti BackendRegistry — bukan melaporkan status dengan kind salah.
func TestBughuntDiscoverRejectsMismatchedDeviceKind(t *testing.T) {
	registry := &AdapterRegistry{}
	provider := &mockAdapterProvider{descriptors: []AdapterDescriptor{
		{Device: Device{Kind: DeviceKindGPU, ID: "gpu:0"}, Capabilities: 0},
	}}
	reg := AdapterRegistration{
		Name:         "test-tpu",
		BuildTag:     AdapterBuildTag("gotorch_tpu_test"),
		Kind:         AdapterKindTPU,
		Targets:      []platform.Target{{OS: "linux", Arch: "amd64"}},
		Provider:     provider,
		Capabilities: 0,
	}
	if err := registry.Register(reg); err != nil {
		t.Fatalf("register: %v", err)
	}
	opts := AdapterDiscoveryOptions{
		Runtime:                 platform.Target{OS: "linux", Arch: "amd64"},
		AllowedAdapterBuildTags: []AdapterBuildTag{AdapterBuildTag("gotorch_tpu_test")},
	}
	if _, err := registry.Discover(context.Background(), opts); err == nil {
		t.Fatal("mismatched device kind accepted by Discover, want error")
	}
}
