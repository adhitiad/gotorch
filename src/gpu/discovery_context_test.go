package gpu_test

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/gpu"
)

func TestDiscoverChecksContextAndConfig(t *testing.T) {
	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := gpu.Discover(canceled, testConfig()); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled discovery error = %v", err)
	}
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if _, err := gpu.Discover(nil, testConfig()); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("nil context error = %v", err)
	}
	if _, err := gpu.Discover(context.Background(), gpu.Config{}); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("invalid config error = %v", err)
	}
}
