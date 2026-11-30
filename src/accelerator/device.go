// Package accelerator defines explicit device, capability, placement, transfer,
// backend-registration, coverage and bounded-operation contracts for optional
// accelerators. It does not allocate storage, move tensor bytes, probe hardware,
// load vendor SDKs, or execute kernels.
package accelerator

import (
	"fmt"
	"strings"
	"unicode"

	"github.com/adhitiad/gotorch/src/errs"
)

// DeviceKind is a vendor-neutral device class. It describes intent, not a
// guarantee that a device is present.
type DeviceKind uint8

const (
	DeviceKindInvalid DeviceKind = iota
	DeviceKindCPU
	DeviceKindGPU
	DeviceKindTPU
	DeviceKindNPU
)

// Valid reports whether the kind is a supported explicit choice. There is no
// implicit or automatic kind.
func (k DeviceKind) Valid() bool { return k >= DeviceKindCPU && k <= DeviceKindNPU }

func (k DeviceKind) String() string {
	switch k {
	case DeviceKindCPU:
		return "cpu"
	case DeviceKindGPU:
		return "gpu"
	case DeviceKindTPU:
		return "tpu"
	case DeviceKindNPU:
		return "npu"
	default:
		return "invalid"
	}
}

const maxDeviceIDBytes = 64

// Device identifies one device explicitly. ID is vendor-scoped, for example
// "cpu:0" or "cuda:0", and comparisons are case-sensitive.
type Device struct {
	Kind DeviceKind
	ID   string
}

// Validate rejects missing, malformed, or unbounded device identities.
func (d Device) Validate() error {
	if !d.Kind.Valid() {
		return fmt.Errorf("%w: device kind %d", errs.ErrInvalidArgument, d.Kind)
	}
	if d.ID == "" {
		return fmt.Errorf("%w: device id is required", errs.ErrInvalidArgument)
	}
	if len(d.ID) > maxDeviceIDBytes {
		return fmt.Errorf("%w: device id exceeds %d bytes", errs.ErrInvalidArgument, maxDeviceIDBytes)
	}
	if strings.TrimSpace(d.ID) != d.ID {
		return fmt.Errorf("%w: device id has surrounding whitespace", errs.ErrInvalidArgument)
	}
	for _, r := range d.ID {
		if r < 0x20 || r == 0x7f || unicode.IsSpace(r) {
			return fmt.Errorf("%w: device id contains whitespace or a control character", errs.ErrInvalidArgument)
		}
	}
	return nil
}

// String renders a canonical device identity.
func (d Device) String() string { return d.Kind.String() + ":" + d.ID }

// Equal reports whether two devices refer to the same explicit identity.
func (d Device) Equal(other Device) bool {
	return d.Kind == other.Kind && d.ID == other.ID
}
