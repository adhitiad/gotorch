package machine

import (
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/platform"
)

func readySnapshot() Snapshot {
	return Snapshot{
		Target:         platform.Target{OS: "windows", Arch: "amd64"},
		Support:        platform.Primary,
		CPU:            compute.CPUFeatures{Architecture: "amd64", Initialized: true},
		ReferenceReady: true,
	}
}

func TestCheckAcceptsSnapshotWithoutSIMD(t *testing.T) {
	snapshot := readySnapshot()
	snapshot.CPU.AVX2 = false
	snapshot.CPU.ASIMD = false
	snapshot.CPU.AES = false
	if err := check(snapshot); err != nil {
		t.Fatalf("optional SIMD features must not gate a machine: %v", err)
	}
}

func TestCheckRejectsUnsupportedTarget(t *testing.T) {
	snapshot := readySnapshot()
	snapshot.Target = platform.Target{OS: "darwin", Arch: "arm64"}
	snapshot.Support = platform.Unsupported
	err := check(snapshot)
	if !errors.Is(err, errs.ErrUnsupportedPlatform) {
		t.Fatalf("error = %v, want ErrUnsupportedPlatform", err)
	}
}

func TestCheckRejectsUninitializedFeatures(t *testing.T) {
	snapshot := readySnapshot()
	snapshot.CPU.Initialized = false
	err := check(snapshot)
	if !errors.Is(err, errs.ErrCPUFeaturesUnavailable) {
		t.Fatalf("error = %v, want ErrCPUFeaturesUnavailable", err)
	}
}

func TestCheckRejectsMissingReference(t *testing.T) {
	snapshot := readySnapshot()
	snapshot.ReferenceReady = false
	err := check(snapshot)
	if !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("error = %v, want ErrUnsupportedBackend", err)
	}
}
