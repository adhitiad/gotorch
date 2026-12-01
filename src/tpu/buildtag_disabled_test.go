//go:build !gotorch_tpu

package tpu_test

import (
	"testing"

	"github.com/adhitiad/gotorch/src/tpu"
)

func TestTPUAdapterBuildTagDisabled(t *testing.T) {
	if tpu.NewTPUAdapter() != nil {
		t.Fatal("TPUAdapter should be nil without gotorch_tpu build tag")
	}
	if tpu.TPURegistration().Name != "" {
		t.Fatal("TPURegistration should be empty without gotorch_tpu build tag")
	}
}
