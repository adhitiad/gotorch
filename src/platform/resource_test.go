package platform

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestDetectResources(t *testing.T) {
	snap, err := DetectResources(".")
	if err != nil {
		// Pada OS yang tidak didukung, error harus eksplisit.
		if errors.Is(err, errs.ErrUnsupportedBackend) {
			t.Skipf("resource detection unsupported: %v", err)
		}
		t.Fatalf("DetectResources: %v", err)
	}
	if snap.CPULogicalCores <= 0 {
		t.Fatalf("CPULogicalCores=%d", snap.CPULogicalCores)
	}
	if snap.RAMTotalBytes <= 0 {
		t.Fatalf("RAMTotalBytes=%d", snap.RAMTotalBytes)
	}
	if snap.RAMFreeBytes < 0 || snap.DiskFreeBytes < 0 {
		t.Fatalf("negative free bytes: %+v", snap)
	}
	if snap.DiskPath == "" {
		t.Fatal("DiskPath empty")
	}
}

func TestExecutionTargetPolicyResolve(t *testing.T) {
	policy := ExecutionTargetPolicy{PreferAccelerator: true, AllowCPUFallback: true}
	d, err := policy.Resolve(false, false)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if !d.Fallback || d.Selected != TargetCPU || d.Reason != FallbackAcceleratorUnavailable {
		t.Fatalf("unexpected decision: %+v", d)
	}

	d, err = policy.Resolve(true, true)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if d.Fallback || d.Selected != TargetAccelerator {
		t.Fatalf("unexpected decision: %+v", d)
	}

	policy.AllowCPUFallback = false
	_, err = policy.Resolve(false, false)
	if !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("expected ErrUnsupportedBackend, got %v", err)
	}
}
