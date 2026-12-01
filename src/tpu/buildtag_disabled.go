//go:build !gotorch_tpu

package tpu

import (
	"context"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
)

// TPUAdapter is not available without the gotorch_tpu build tag.
type TPUAdapter struct{}

// NewTPUAdapter returns nil when the build tag is not set.
func NewTPUAdapter() *TPUAdapter { return nil }

// Discover is not available without the build tag.
func (a *TPUAdapter) Discover(ctx context.Context) ([]accelerator.AdapterDescriptor, error) {
	return nil, errs.ErrUnsupportedBackend
}

// TPURegistration is not available without the build tag.
func TPURegistration() accelerator.AdapterRegistration {
	return accelerator.AdapterRegistration{}
}
