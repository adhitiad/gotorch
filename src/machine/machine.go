// Package machine implements the mandatory compute-machine gate for GoTorch
// modules. Pure Go remains the reference path; optional SIMD capabilities are
// reported but never required for a machine to be accepted.
package machine

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/platform"
)

// Snapshot is the immutable set of machine facts used by Check.
type Snapshot struct {
	Target         platform.Target
	Support        platform.SupportLevel
	CPU            compute.CPUFeatures
	ReferenceReady bool
}

// Inspect returns a snapshot of the current process machine without enforcing
// the gate. It performs no allocation beyond the CPU feature snapshot.
func Inspect() Snapshot {
	target := platform.Current()
	return Snapshot{
		Target:         target,
		Support:        target.SupportLevel(),
		CPU:            compute.DetectCPUFeatures(),
		ReferenceReady: compute.NewReferenceCPUBackend() != nil,
	}
}

// Check enforces the mandatory machine gate. It rejects an unsupported
// OS/architecture target, an untrustworthy CPU feature snapshot, and a missing
// Pure Go reference backend. AVX2, ASIMD and AES are optional optimizations and
// are deliberately not required. Check is read-only and safe for concurrent use.
func Check() error {
	return check(Inspect())
}

func check(snapshot Snapshot) error {
	if !snapshot.Target.Supported() {
		return fmt.Errorf("%w: %s/%s (%s)", errs.ErrUnsupportedPlatform,
			snapshot.Target.OS, snapshot.Target.Arch, snapshot.Support)
	}
	if !snapshot.CPU.Initialized {
		return fmt.Errorf("%w: %s/%s", errs.ErrCPUFeaturesUnavailable,
			snapshot.Target.OS, snapshot.Target.Arch)
	}
	if !snapshot.ReferenceReady {
		return fmt.Errorf("%w: pure Go reference backend", errs.ErrUnsupportedBackend)
	}
	return nil
}
