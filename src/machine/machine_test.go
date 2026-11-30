package machine_test

import (
	"fmt"
	"os"
	"runtime"
	"testing"

	"github.com/adhitiad/gotorch/src/machine"
	"github.com/adhitiad/gotorch/src/platform"
)

// TestMain enforces the mandatory machine gate for this package's test binary.
func TestMain(m *testing.M) {
	if err := machine.Check(); err != nil {
		fmt.Fprintln(os.Stderr, "machine check failed:", err)
		os.Exit(1)
	}
	os.Exit(m.Run())
}

func TestCheckAcceptsCurrentMachine(t *testing.T) {
	if err := machine.Check(); err != nil {
		t.Fatalf("Check on current machine: %v", err)
	}
}

func TestInspectMatchesRuntime(t *testing.T) {
	snapshot := machine.Inspect()
	want := platform.Current()
	if snapshot.Target != want {
		t.Fatalf("Target = %+v, want %+v", snapshot.Target, want)
	}
	if snapshot.Support != want.SupportLevel() {
		t.Fatalf("Support = %s, want %s", snapshot.Support, want.SupportLevel())
	}
	if snapshot.CPU.Architecture != runtime.GOARCH {
		t.Fatalf("CPU.Architecture = %q, want %q", snapshot.CPU.Architecture, runtime.GOARCH)
	}
	if !snapshot.CPU.Initialized {
		t.Fatal("CPU feature snapshot is not initialized on the current machine")
	}
	if !snapshot.ReferenceReady {
		t.Fatal("Pure Go reference backend is not ready on the current machine")
	}
}
