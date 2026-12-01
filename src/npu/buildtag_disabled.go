//go:build !gotorch_npu

package npu

import (
	"context"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
)

// NPUAdapter is not available without the gotorch_npu build tag.
type NPUAdapter struct{}

// NewNPUAdapter returns nil when the build tag is not set.
func NewNPUAdapter() *NPUAdapter { return nil }

// Discover is not available without the build tag.
func (a *NPUAdapter) Discover(ctx context.Context) ([]accelerator.AdapterDescriptor, error) {
	return nil, errs.ErrUnsupportedBackend
}

// NPURegistration is not available without the build tag.
func NPURegistration() accelerator.AdapterRegistration {
	return accelerator.AdapterRegistration{}
}
