package accelerator

import (
	"context"
	"fmt"
	"reflect"

	"github.com/adhitiad/gotorch/src/errs"
)

// TransferKind names an explicit source-to-destination direction. There is no
// inferred direction.
type TransferKind uint8

const (
	TransferInvalid TransferKind = iota
	HostToDevice
	DeviceToHost
	DeviceToDevice
)

// Valid reports whether the transfer direction is declared.
func (k TransferKind) Valid() bool {
	return k == HostToDevice || k == DeviceToHost || k == DeviceToDevice
}

func (k TransferKind) String() string {
	switch k {
	case HostToDevice:
		return "host-to-device"
	case DeviceToHost:
		return "device-to-host"
	case DeviceToDevice:
		return "device-to-device"
	default:
		return "invalid"
	}
}

// Fallback controls whether a Pure Go host path may be used. FallbackNone is
// the zero value and forbids fallback; FallbackPureGo must be requested
// explicitly and is reported in the receipt.
type Fallback uint8

const (
	FallbackNone Fallback = iota
	FallbackPureGo
)

// Valid reports whether the fallback policy is declared.
func (f Fallback) Valid() bool { return f == FallbackNone || f == FallbackPureGo }

func (f Fallback) String() string {
	switch f {
	case FallbackNone:
		return "none"
	case FallbackPureGo:
		return "pure-go"
	default:
		return "invalid"
	}
}

// TransferRequest describes tensor bytes moving between explicitly placed
// buffers. It contains no pointers, vendor handles, or tensor data.
type TransferRequest struct {
	Kind        TransferKind
	Source      BufferDescriptor
	Destination BufferDescriptor
	Fallback    Fallback
}

// Validate checks direction, buffer descriptors, byte agreement and fallback.
func (r TransferRequest) Validate() error {
	if !r.Kind.Valid() {
		return fmt.Errorf("%w: transfer kind %d", errs.ErrInvalidArgument, r.Kind)
	}
	if err := r.Source.Validate(); err != nil {
		return fmt.Errorf("source: %w", err)
	}
	if err := r.Destination.Validate(); err != nil {
		return fmt.Errorf("destination: %w", err)
	}
	if !r.Fallback.Valid() {
		return fmt.Errorf("%w: fallback %d", errs.ErrInvalidArgument, r.Fallback)
	}
	if r.Fallback == FallbackPureGo && r.Kind != HostToDevice {
		return fmt.Errorf("%w: Pure Go fallback is only defined for host-to-device",
			errs.ErrInvalidArgument)
	}
	if r.Fallback == FallbackPureGo && r.Source.Placement.Kind != PlacementHost {
		return fmt.Errorf("%w: Pure Go fallback requires a caller-owned host source",
			errs.ErrInvalidArgument)
	}
	if r.Source.Bytes != r.Destination.Bytes {
		return fmt.Errorf("%w: source bytes %d, destination bytes %d",
			errs.ErrInvalidArgument, r.Source.Bytes, r.Destination.Bytes)
	}
	hostKind := func(k PlacementKind) bool {
		return k == PlacementHost || k == PlacementPinned
	}
	switch r.Kind {
	case HostToDevice:
		if !hostKind(r.Source.Placement.Kind) || r.Destination.Placement.Kind != PlacementDevice {
			return fmt.Errorf("%w: %s requires host/pinned source and device destination",
				errs.ErrInvalidArgument, r.Kind)
		}
	case DeviceToHost:
		if r.Source.Placement.Kind != PlacementDevice || !hostKind(r.Destination.Placement.Kind) {
			return fmt.Errorf("%w: %s requires device source and host/pinned destination",
				errs.ErrInvalidArgument, r.Kind)
		}
	case DeviceToDevice:
		if r.Source.Placement.Kind != PlacementDevice || r.Destination.Placement.Kind != PlacementDevice {
			return fmt.Errorf("%w: %s requires device source and device destination",
				errs.ErrInvalidArgument, r.Kind)
		}
	}
	return nil
}

// Receipt records where bytes actually landed and whether the declared Pure Go
// fallback path was used. A fallback receipt always describes caller-owned
// host bytes.
type Receipt struct {
	Effective    BufferDescriptor
	Bytes        int64
	FallbackUsed bool
}

// Validate checks the receipt without comparing it to a request.
func (r Receipt) Validate() error {
	if err := r.Effective.Validate(); err != nil {
		return fmt.Errorf("effective buffer: %w", err)
	}
	if r.Bytes != r.Effective.Bytes {
		return fmt.Errorf("%w: receipt bytes %d, effective bytes %d",
			errs.ErrInvalidArgument, r.Bytes, r.Effective.Bytes)
	}
	if r.FallbackUsed &&
		(r.Effective.Placement.Kind != PlacementHost || r.Effective.Ownership != OwnershipCaller) {
		return fmt.Errorf("%w: Pure Go fallback must return caller-owned host bytes", errs.ErrInvalidState)
	}
	return nil
}

// ValidateFor checks that the receipt is a legal result of the request.
func (r Receipt) ValidateFor(request TransferRequest) error {
	if err := request.Validate(); err != nil {
		return err
	}
	if err := r.Validate(); err != nil {
		return err
	}
	if r.Bytes != request.Destination.Bytes {
		return fmt.Errorf("%w: receipt bytes %d, request bytes %d",
			errs.ErrInvalidArgument, r.Bytes, request.Destination.Bytes)
	}
	if r.FallbackUsed {
		if request.Fallback != FallbackPureGo {
			return fmt.Errorf("%w: fallback was not permitted by the request", errs.ErrUnsupportedOperation)
		}
		if r.Effective != request.Source {
			return fmt.Errorf("%w: fallback receipt must retain the source host buffer", errs.ErrInvalidState)
		}
		return nil
	}
	if r.Effective != request.Destination {
		return fmt.Errorf("%w: receipt does not match the requested destination", errs.ErrInvalidState)
	}
	return nil
}

// Transferer performs an explicitly requested transfer. Implementations must
// validate the request, honor cancellation at safe boundaries, never retain
// caller-owned bytes after the call returns, and release adapter-owned buffers
// through Buffer.Close.
type Transferer interface {
	Transfer(context.Context, TransferRequest) (Receipt, error)
}

// ExecuteTransfer validates the boundary before invoking an adapter and
// validates its receipt before returning it to the caller.
func ExecuteTransfer(ctx context.Context, transferer Transferer, request TransferRequest) (Receipt, error) {
	if isNilValue(ctx) || isNilValue(transferer) {
		return Receipt{}, fmt.Errorf("%w: context and transferer are required", errs.ErrInvalidArgument)
	}
	if err := request.Validate(); err != nil {
		return Receipt{}, err
	}
	if err := ctx.Err(); err != nil {
		return Receipt{}, err
	}
	receipt, err := transferer.Transfer(ctx, request)
	if err != nil {
		return Receipt{}, fmt.Errorf("transfer %s: %w", request.Kind, err)
	}
	if err := receipt.ValidateFor(request); err != nil {
		return Receipt{}, err
	}
	return receipt, nil
}

// PureGoFallbackReceipt builds the receipt for an explicitly permitted
// host-to-device fallback. It copies no bytes and creates no device buffer: the
// caller keeps the source host descriptor and must run the Pure Go reference
// path instead of any device kernel.
func PureGoFallbackReceipt(request TransferRequest) (Receipt, error) {
	if err := request.Validate(); err != nil {
		return Receipt{}, err
	}
	if request.Fallback != FallbackPureGo {
		return Receipt{}, fmt.Errorf("%w: fallback was not requested", errs.ErrUnsupportedOperation)
	}
	receipt := Receipt{
		Effective:    request.Source,
		Bytes:        request.Source.Bytes,
		FallbackUsed: true,
	}
	if err := receipt.ValidateFor(request); err != nil {
		return Receipt{}, err
	}
	return receipt, nil
}

func isNilValue(value any) bool {
	if value == nil {
		return true
	}
	v := reflect.ValueOf(value)
	switch v.Kind() {
	case reflect.Chan, reflect.Func, reflect.Interface, reflect.Map, reflect.Pointer, reflect.Slice:
		return v.IsNil()
	default:
		return false
	}
}
