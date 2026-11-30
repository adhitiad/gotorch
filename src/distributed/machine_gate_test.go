// TestMain enforces the mandatory compute-machine gate before any module test
// in this package is allowed to run. The gate is explicit: no init side effects.
package distributed_test

import (
	"fmt"
	"os"
	"testing"

	"github.com/adhitiad/gotorch/src/machine"
)

func TestMain(m *testing.M) {
	if err := machine.Check(); err != nil {
		fmt.Fprintln(os.Stderr, "machine check failed:", err)
		os.Exit(1)
	}
	os.Exit(m.Run())
}
