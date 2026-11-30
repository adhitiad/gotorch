//go:build !gotorch_gpu

package gpu

import "testing"

func TestBuildTagDisabledByDefault(t *testing.T) {
	if buildTagEnabled {
		t.Fatal("gotorch_gpu must not be enabled in a default build")
	}
}
