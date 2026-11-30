package accelerator

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

var (
	// ErrAllocationLimit reports a reservation that exceeds an explicit budget.
	ErrAllocationLimit = errors.New("gotorch: accelerator allocation limit")
	// ErrProviderFailure reports an opt-in adapter failure that is not a
	// unsupported-backend or unsupported-operation condition.
	ErrProviderFailure = errors.New("gotorch: accelerator provider failure")
	// ErrParityMismatch reports output that exceeds the declared tolerance.
	ErrParityMismatch = errors.New("gotorch: accelerator numerical parity mismatch")
)

// ErrorClass is the stable taxonomy for accelerator operation failures.
type ErrorClass uint8

const (
	ErrorClassUnknown ErrorClass = iota
	ErrorClassInvalidArgument
	ErrorClassUnsupportedBackend
	ErrorClassUnsupportedOperation
	ErrorClassResourceExhausted
	ErrorClassCanceled
	ErrorClassTimeout
	ErrorClassProviderFailure
	ErrorClassParityMismatch
	ErrorClassInvalidState
)

var errorClasses = [...]ErrorClass{
	ErrorClassInvalidArgument,
	ErrorClassUnsupportedBackend,
	ErrorClassUnsupportedOperation,
	ErrorClassResourceExhausted,
	ErrorClassCanceled,
	ErrorClassTimeout,
	ErrorClassProviderFailure,
	ErrorClassParityMismatch,
	ErrorClassInvalidState,
}

// Valid reports whether the class is declared.
func (c ErrorClass) Valid() bool {
	for _, candidate := range errorClasses {
		if c == candidate {
			return true
		}
	}
	return false
}

func (c ErrorClass) String() string {
	switch c {
	case ErrorClassInvalidArgument:
		return "invalid-argument"
	case ErrorClassUnsupportedBackend:
		return "unsupported-backend"
	case ErrorClassUnsupportedOperation:
		return "unsupported-operation"
	case ErrorClassResourceExhausted:
		return "resource-exhausted"
	case ErrorClassCanceled:
		return "canceled"
	case ErrorClassTimeout:
		return "timeout"
	case ErrorClassProviderFailure:
		return "provider-failure"
	case ErrorClassParityMismatch:
		return "parity-mismatch"
	case ErrorClassInvalidState:
		return "invalid-state"
	default:
		return "unknown"
	}
}

// Sentinel returns the canonical error matched by errors.Is for this class.
func (c ErrorClass) Sentinel() error {
	switch c {
	case ErrorClassInvalidArgument:
		return errs.ErrInvalidArgument
	case ErrorClassUnsupportedBackend:
		return errs.ErrUnsupportedBackend
	case ErrorClassUnsupportedOperation:
		return errs.ErrUnsupportedOperation
	case ErrorClassResourceExhausted:
		return ErrAllocationLimit
	case ErrorClassCanceled:
		return context.Canceled
	case ErrorClassTimeout:
		return context.DeadlineExceeded
	case ErrorClassProviderFailure:
		return ErrProviderFailure
	case ErrorClassParityMismatch:
		return ErrParityMismatch
	case ErrorClassInvalidState:
		return errs.ErrInvalidState
	default:
		return nil
	}
}

// OperationError adds accelerator context to a classified cause. It supports
// errors.Is against both the class sentinel and the wrapped cause.
type OperationError struct {
	Class     ErrorClass
	Backend   string
	Device    Device
	Operation string
	Cause     error
}

// NewOperationError builds a classified error. Invalid classification input
// returns a plain errs.ErrInvalidArgument error instead of an OperationError.
func NewOperationError(class ErrorClass, backend string, device Device, operation string, cause error) error {
	if !class.Valid() {
		return fmt.Errorf("%w: error class %d", errs.ErrInvalidArgument, class)
	}
	if backend != "" && !validToken(backend, maxBackendNameBytes) {
		return fmt.Errorf("%w: backend %q", errs.ErrInvalidArgument, backend)
	}
	if !validToken(operation, maxOperatorBytes) {
		return fmt.Errorf("%w: operation %q", errs.ErrInvalidArgument, operation)
	}
	if cause == nil {
		return fmt.Errorf("%w: error cause is required", errs.ErrInvalidArgument)
	}
	return &OperationError{
		Class:     class,
		Backend:   backend,
		Device:    device,
		Operation: operation,
		Cause:     cause,
	}
}

func (e *OperationError) Error() string {
	if e == nil {
		return "<nil>"
	}
	var out strings.Builder
	out.WriteString("gotorch accelerator ")
	out.WriteString(e.Class.String())
	if e.Backend != "" {
		out.WriteString(" backend=")
		out.WriteString(e.Backend)
	}
	if e.Device.Validate() == nil {
		out.WriteString(" device=")
		out.WriteString(e.Device.String())
	}
	if e.Operation != "" {
		out.WriteString(" op=")
		out.WriteString(e.Operation)
	}
	if e.Cause != nil {
		out.WriteString(": ")
		out.WriteString(e.Cause.Error())
	}
	return out.String()
}

// Is matches the class sentinel and delegates to the wrapped cause.
func (e *OperationError) Is(target error) bool {
	if e == nil || target == nil {
		return false
	}
	if sentinel := e.Class.Sentinel(); sentinel != nil && target == sentinel {
		return true
	}
	return errors.Is(e.Cause, target)
}

// Unwrap exposes the wrapped cause.
func (e *OperationError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Cause
}

// Classify maps an error to a declared ErrorClass. Unrecognized errors and nil
// return ErrorClassUnknown.
func Classify(err error) ErrorClass {
	if err == nil {
		return ErrorClassUnknown
	}
	var operationErr *OperationError
	if errors.As(err, &operationErr) && operationErr.Class.Valid() {
		return operationErr.Class
	}
	for _, class := range errorClasses {
		sentinel := class.Sentinel()
		if sentinel != nil && errors.Is(err, sentinel) {
			return class
		}
	}
	return ErrorClassUnknown
}

const maxOperationTimeout = 15 * time.Minute

// OperationPolicy bounds one accelerator operation workflow. Timeout is
// mandatory and capped so a caller cannot create an effectively unbounded wait.
type OperationPolicy struct {
	Limits  ResourceLimits
	Timeout time.Duration
}

// Validate checks the resource limits and timeout.
func (p OperationPolicy) Validate() error {
	if err := p.Limits.Validate(); err != nil {
		return err
	}
	if p.Timeout <= 0 || p.Timeout > maxOperationTimeout {
		return fmt.Errorf("%w: operation timeout %s", errs.ErrInvalidArgument, p.Timeout)
	}
	return nil
}

// BeginOperation validates the policy and derives a bounded context. The
// caller must call cancel to release the timer. Cancellation is checked before
// the derived context is created.
func BeginOperation(ctx context.Context, policy OperationPolicy) (context.Context, context.CancelFunc, error) {
	if isNilValue(ctx) {
		return nil, nil, fmt.Errorf("%w: context is required", errs.ErrInvalidArgument)
	}
	if err := policy.Validate(); err != nil {
		return nil, nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	bounded, cancel := context.WithTimeout(ctx, policy.Timeout)
	return bounded, cancel, nil
}
