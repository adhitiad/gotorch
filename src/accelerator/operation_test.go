package accelerator_test

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/accelerator"
	"github.com/adhitiad/gotorch/src/errs"
)

func TestErrorClasses(t *testing.T) {
	if accelerator.ErrorClassUnknown.Valid() {
		t.Fatal("ErrorClassUnknown must not be valid")
	}
	classes := []struct {
		class    accelerator.ErrorClass
		sentinel error
		label    string
	}{
		{accelerator.ErrorClassInvalidArgument, errs.ErrInvalidArgument, "invalid-argument"},
		{accelerator.ErrorClassUnsupportedBackend, errs.ErrUnsupportedBackend, "unsupported-backend"},
		{accelerator.ErrorClassUnsupportedOperation, errs.ErrUnsupportedOperation, "unsupported-operation"},
		{accelerator.ErrorClassResourceExhausted, accelerator.ErrAllocationLimit, "resource-exhausted"},
		{accelerator.ErrorClassCanceled, context.Canceled, "canceled"},
		{accelerator.ErrorClassTimeout, context.DeadlineExceeded, "timeout"},
		{accelerator.ErrorClassProviderFailure, accelerator.ErrProviderFailure, "provider-failure"},
		{accelerator.ErrorClassParityMismatch, accelerator.ErrParityMismatch, "parity-mismatch"},
		{accelerator.ErrorClassInvalidState, errs.ErrInvalidState, "invalid-state"},
	}
	for _, candidate := range classes {
		if !candidate.class.Valid() {
			t.Errorf("class %v is not valid", candidate.class)
		}
		if got := candidate.class.String(); got != candidate.label {
			t.Errorf("String() = %q, want %q", got, candidate.label)
		}
		if candidate.class.Sentinel() != candidate.sentinel {
			t.Errorf("Sentinel() = %v, want %v", candidate.class.Sentinel(), candidate.sentinel)
		}
		if got := accelerator.Classify(candidate.sentinel); got != candidate.class {
			t.Errorf("Classify(%v) = %v, want %v", candidate.sentinel, got, candidate.class)
		}
	}
	if accelerator.ErrorClassUnknown.Sentinel() != nil {
		t.Fatal("ErrorClassUnknown must not have a sentinel")
	}
	if got := accelerator.ErrorClassUnknown.String(); got != "unknown" {
		t.Fatalf("unknown label = %q", got)
	}
	if got := accelerator.ErrorClass(200); got.Valid() {
		t.Fatal("undeclared class must be invalid")
	}
}

func TestOperationErrorWrapping(t *testing.T) {
	cause := fmt.Errorf("sdk: %w", accelerator.ErrProviderFailure)
	device := accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"}

	operationErr := accelerator.NewOperationError(
		accelerator.ErrorClassProviderFailure, "cuda", device, "matmul", cause)
	if operationErr == nil {
		t.Fatal("NewOperationError() = nil")
	}
	if !errors.Is(operationErr, accelerator.ErrProviderFailure) {
		t.Fatal("errors.Is does not match the wrapped cause")
	}
	if accelerator.Classify(operationErr) != accelerator.ErrorClassProviderFailure {
		t.Fatalf("Classify() = %v", accelerator.Classify(operationErr))
	}
	wrapped := fmt.Errorf("execute: %w", operationErr)
	if accelerator.Classify(wrapped) != accelerator.ErrorClassProviderFailure {
		t.Fatalf("Classify(wrapped) = %v", accelerator.Classify(wrapped))
	}
	var target *accelerator.OperationError
	if !errors.As(wrapped, &target) {
		t.Fatal("errors.As could not extract OperationError")
	}
	if target.Backend != "cuda" || !target.Device.Equal(device) || target.Operation != "matmul" {
		t.Fatalf("OperationError = %+v", target)
	}
	if target.Error() == "" {
		t.Fatal("Error() is empty")
	}

	var nilErr *accelerator.OperationError
	if nilErr.Error() != "<nil>" || nilErr.Unwrap() != nil {
		t.Fatal("nil OperationError did not degrade safely")
	}
	if nilErr.Is(errs.ErrInvalidArgument) {
		t.Fatal("nil OperationError matched an error")
	}
}

func TestNewOperationErrorValidation(t *testing.T) {
	device := accelerator.Device{Kind: accelerator.DeviceKindGPU, ID: "cuda:0"}
	cause := errors.New("cause")
	invalid := []error{
		accelerator.NewOperationError(accelerator.ErrorClassUnknown, "cuda", device, "matmul", cause),
		accelerator.NewOperationError(accelerator.ErrorClassInvalidState, "bad name", device, "matmul", cause),
		accelerator.NewOperationError(accelerator.ErrorClassInvalidState, "cuda", device, "bad op", cause),
		accelerator.NewOperationError(accelerator.ErrorClassInvalidState, "cuda", device, "matmul", nil),
	}
	for _, err := range invalid {
		wantError(t, err, errs.ErrInvalidArgument)
	}
	if got := accelerator.Classify(nil); got != accelerator.ErrorClassUnknown {
		t.Fatalf("Classify(nil) = %v", got)
	}
	if got := accelerator.Classify(errors.New("random")); got != accelerator.ErrorClassUnknown {
		t.Fatalf("Classify(random) = %v", got)
	}
}

func TestOperationPolicyAndBeginOperation(t *testing.T) {
	limits := accelerator.ResourceLimits{MaxBytes: 1024, MaxBuffers: 2, MaxOperations: 2}
	valid := accelerator.OperationPolicy{Limits: limits, Timeout: time.Second}
	if err := valid.Validate(); err != nil {
		t.Fatalf("Validate() = %v, want nil", err)
	}

	invalid := []accelerator.OperationPolicy{
		{},
		{Limits: limits},
		{Limits: limits, Timeout: -time.Second},
		{Limits: limits, Timeout: 16 * time.Minute},
	}
	for _, policy := range invalid {
		wantError(t, policy.Validate(), errs.ErrInvalidArgument)
	}

	bounded, cancel, err := accelerator.BeginOperation(context.Background(), valid)
	if err != nil {
		t.Fatal(err)
	}
	defer cancel()
	if deadline, ok := bounded.Deadline(); !ok || deadline.IsZero() {
		t.Fatal("BeginOperation did not set a deadline")
	}
	if bounded.Err() != nil {
		t.Fatalf("bounded context is done: %v", bounded.Err())
	}

	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	_, _, err = accelerator.BeginOperation(nil, valid)
	wantError(t, err, errs.ErrInvalidArgument)
	var typedNilContext *stubContext
	_, _, err = accelerator.BeginOperation(typedNilContext, valid)
	wantError(t, err, errs.ErrInvalidArgument)

	canceled, cancelCanceled := context.WithCancel(context.Background())
	cancelCanceled()
	defer cancelCanceled()
	_, _, err = accelerator.BeginOperation(canceled, valid)
	wantError(t, err, context.Canceled)
}
