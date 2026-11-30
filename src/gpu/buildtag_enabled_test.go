//go:build gotorch_gpu

package gpu

import "testing"

func TestBuildTagEnabled(t *testing.T) {
	if !buildTagEnabled {
		t.Fatal("gotorch_gpu build tag was requested but not detected")
	}
}
