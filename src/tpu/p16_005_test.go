//go:build gotorch_tpu

package tpu_test

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tpu"
)

func TestTPUAdapterParityCoverage(t *testing.T) {
	adapter := tpu.NewTPUAdapter()
	if adapter == nil {
		t.Fatal("adapter is nil")
	}
	descriptors, err := adapter.Discover(context.Background())
	if err != nil {
		t.Fatalf("Discover: %v", err)
	}

	// Every declared TPU device must have valid coverage-relevant fields.
	for i, d := range descriptors {
		if d.Device.Kind != accelerator.DeviceKindTPU {
			t.Errorf("descriptor %d: kind = %v, want TPU", i, d.Device.Kind)
		}
		if d.RuntimeVersion == "" {
			t.Errorf("descriptor %d: missing RuntimeVersion", i)
		}
		if d.DriverVersion == "" {
			t.Errorf("descriptor %d: missing DriverVersion", i)
		}
		if d.MaxBatchSize <= 0 {
			t.Errorf("descriptor %d: MaxBatchSize = %d", i, d.MaxBatchSize)
		}
		if d.MaxMemoryBytes <= 0 {
			t.Errorf("descriptor %d: MaxMemoryBytes = %d", i, d.MaxMemoryBytes)
		}
		if !d.Capabilities.Valid() {
			t.Errorf("descriptor %d: capabilities invalid", i)
		}
	}

	// TPU registration coverage must declare the supported operator set at
	// experimental or better for parity.
	reg := tpu.TPURegistration()
	if reg.Coverage == nil {
		t.Fatal("registration coverage is nil")
	}
	expectedOps := []struct {
		op   accelerator.Operator
		dt   dtype.DType
	}{
		{"add", dtype.Float32},
		{"mul", dtype.Float32},
		{"matmul", dtype.Float32},
		{"relu", dtype.Float32},
		{"sum", dtype.Float32},
	}
	for _, e := range expectedOps {
		entry, ok := reg.Coverage.Lookup(e.op, e.dt)
		if !ok {
			t.Errorf("coverage missing op=%q dtype=%s", e.op, e.dt)
			continue
		}
		if entry.Status < accelerator.CoverageExperimental {
			t.Errorf("coverage op=%q dtype=%s status=%s, want >= experimental",
				e.op, e.dt, entry.Status)
		}
		if !entry.Tolerance.Valid() {
			t.Errorf("coverage op=%q dtype=%s tolerance invalid", e.op, e.dt)
		}
	}

	// Declared capabilities must be valid.
	if !reg.Capabilities.Valid() {
		t.Fatal("registration capabilities invalid")
	}
	required, err := accelerator.NewAdapterCapabilities(
		accelerator.AdapterCapFP16,
		accelerator.AdapterCapBF16,
		accelerator.AdapterCapMatrixMultiply,
	)
	if err != nil {
		t.Fatalf("NewAdapterCapabilities: %v", err)
	}
	if !reg.Capabilities.Contains(required) {
		t.Fatal("registration missing required capabilities")
	}
}

func TestTPUAdapterBoundedAllocation(t *testing.T) {
	adapter := tpu.NewTPUAdapter()
	if adapter == nil {
		t.Fatal("adapter is nil")
	}

	// Budget with tight limits must reject oversized reservations.
	limits := accelerator.ResourceLimits{
		MaxBytes:      1024,
		MaxBuffers:    1,
		MaxOperations: 1,
	}
	budget, err := accelerator.NewBudget(limits)
	if err != nil {
		t.Fatalf("NewBudget: %v", err)
	}

	// Small reservation succeeds.
	if err := budget.Reserve(accelerator.ResourceRequest{Bytes: 512, Buffers: 1, Operations: 1}); err != nil {
		t.Fatalf("Reserve small: %v", err)
	}

	// Oversized byte reservation must fail with ErrAllocationLimit.
	if err := budget.Reserve(accelerator.ResourceRequest{Bytes: 1024 * 1024}); !errors.Is(err, accelerator.ErrAllocationLimit) {
		t.Fatalf("Reserve oversized: expected ErrAllocationLimit, got %v", err)
	}

	// Oversized buffer reservation must fail.
	budget2, err := accelerator.NewBudget(accelerator.ResourceLimits{
		MaxBytes:      1 << 30, // 1 GiB, valid but small buffers limit
		MaxBuffers:    1,
		MaxOperations: 1,
	})
	if err != nil {
		t.Fatalf("NewBudget2: %v", err)
	}
	if err := budget2.Reserve(accelerator.ResourceRequest{Buffers: 2}); !errors.Is(err, accelerator.ErrAllocationLimit) {
		t.Fatalf("Reserve oversized buffers: expected ErrAllocationLimit, got %v", err)
	}

	// Release returns resources.
	if err := budget.Release(accelerator.ResourceRequest{Bytes: 512, Buffers: 1, Operations: 1}); err != nil {
		t.Fatalf("Release: %v", err)
	}
	usage := budget.Usage()
	if usage.Bytes != 0 || usage.Buffers != 0 || usage.Operations != 0 {
		t.Fatalf("usage after release = %+v, want all zero", usage)
	}

	// Invalid limits must be rejected.
	_, err = accelerator.NewBudget(accelerator.ResourceLimits{})
	if err == nil {
		t.Fatal("NewBudget with zero limits should fail")
	}
}

func TestTPUAdapterCancellationAndTimeout(t *testing.T) {
	adapter := tpu.NewTPUAdapter()
	if adapter == nil {
		t.Fatal("adapter is nil")
	}

	// Cancellation during Discover.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := adapter.Discover(ctx)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("Discover canceled: expected context.Canceled, got %v", err)
	}

	// Timeout via BeginOperation with a very short timeout.
	policy := accelerator.OperationPolicy{
		Limits: accelerator.ResourceLimits{
			MaxBytes:      1 << 20,
			MaxBuffers:    1,
			MaxOperations: 1,
		},
		Timeout: 1 * time.Nanosecond, // effectively immediate timeout
	}
	bounded, cancelFn, err := accelerator.BeginOperation(context.Background(), policy)
	if err != nil {
		t.Fatalf("BeginOperation: %v", err)
	}
	defer cancelFn()

	// The derived context should already be expired or expire immediately.
	select {
	case <-bounded.Done():
		// Expected: timeout/cancellation already triggered.
	default:
		// Give it a moment; with 1ns timeout it should be done quickly.
		time.Sleep(10 * time.Millisecond)
	}
	if bounded.Err() == nil {
		t.Fatal("bounded context should be expired due to short timeout")
	}
}

func TestTPUAdapterTimeoutSentinel(t *testing.T) {
	// ErrorClassTimeout sentinel is context.DeadlineExceeded.
	if accelerator.ErrorClassTimeout.Sentinel() != context.DeadlineExceeded {
		t.Fatal("ErrorClassTimeout sentinel mismatch")
	}
	if accelerator.ErrorClassCanceled.Sentinel() != context.Canceled {
		t.Fatal("ErrorClassCanceled sentinel mismatch")
	}
	if accelerator.ErrorClassResourceExhausted.Sentinel() != accelerator.ErrAllocationLimit {
		t.Fatal("ErrorClassResourceExhausted sentinel mismatch")
	}
	if accelerator.ErrorClassParityMismatch.Sentinel() != accelerator.ErrParityMismatch {
		t.Fatal("ErrorClassParityMismatch sentinel mismatch")
	}
}

func TestTPUAdapterOperationErrorClassification(t *testing.T) {
	cause := errs.ErrInvalidArgument
	err := accelerator.NewOperationError(
		accelerator.ErrorClassInvalidArgument,
		"tpu-reference",
		accelerator.Device{Kind: accelerator.DeviceKindTPU, ID: "tpu:0"},
		"discover",
		cause,
	)
	if err == nil {
		t.Fatal("NewOperationError returned nil")
	}
	if !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("OperationError should wrap ErrInvalidArgument: %v", err)
	}
	if accelerator.Classify(err) != accelerator.ErrorClassInvalidArgument {
		t.Fatalf("Classify = %v, want InvalidArgument", accelerator.Classify(err))
	}
}
