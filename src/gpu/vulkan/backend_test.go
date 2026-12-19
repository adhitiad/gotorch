package vulkan

import (
	"context"
	"testing"

	"github.com/adhitiad/gotorch/src/accelerator"
)

func TestDiscoverDisabled(t *testing.T) {
	result, err := Discover(context.Background(), DefaultConfig())
	if err != nil {
		t.Fatalf("Discover: %v", err)
	}
	if len(result.Backends) != 0 {
		t.Fatalf("expected no backends, got %d", len(result.Backends))
	}
}

func TestDiscoverEnabledWithoutBuildTag(t *testing.T) {
	cfg := Config{Enabled: true, Device: accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "vulkan:0"}}
	result, err := Discover(context.Background(), cfg)
	if err != nil {
		t.Fatalf("Discover: %v", err)
	}
	if buildTagEnabled && len(result.Backends) != 1 {
		t.Fatalf("expected 1 backend when tag enabled, got %d", len(result.Backends))
	}
	if !buildTagEnabled && len(result.Backends) != 0 {
		t.Fatalf("expected 0 backends when tag disabled, got %d", len(result.Backends))
	}
}

func TestAvailable(t *testing.T) {
	if !buildTagEnabled {
		// Stub: tidak boleh mengklaim runtime fisik.
		if Available() {
			t.Fatal("stub backend should not report physical runtime available")
		}
		return
	}
	// Backend fisik: Available() mencerminkan deteksi hardware host dan tidak
	// di-assert false di sini; bukti eksekusi ada di tes hardware-gated.
	_ = Available()
}
