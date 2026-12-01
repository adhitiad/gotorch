//go:build !gotorch_npu

package npu_test

import (
	"testing"

	"github.com/adhitiad/gotorch/src/npu"
)

func TestNPUAdapterBuildTagDisabled(t *testing.T) {
	if npu.NewNPUAdapter() != nil {
		t.Fatal("NPUAdapter should be nil without gotorch_npu build tag")
	}
	if npu.NPURegistration().Name != "" {
		t.Fatal("NPURegistration should be empty without gotorch_npu build tag")
	}
}
