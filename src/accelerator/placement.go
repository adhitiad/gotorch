package accelerator

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// PlacementKind identifies where tensor bytes reside. It does not imply that a
// transfer or kernel execution has occurred.
type PlacementKind uint8

const (
	PlacementInvalid PlacementKind = iota
	PlacementHost
	PlacementDevice
)

// Valid reports whether the placement kind is declared.
func (k PlacementKind) Valid() bool { return k == PlacementHost || k == PlacementDevice }

func (k PlacementKind) String() string {
	switch k {
	case PlacementHost:
		return "host"
	case PlacementDevice:
		return "device"
	default:
		return "invalid"
	}
}

// Placement binds one explicit device to a storage location. Host placement
// must name the CPU device; device placement must name a non-CPU device.
type Placement struct {
	Device Device
	Kind   PlacementKind
}

// Validate checks the device and the host/device consistency rule.
func (p Placement) Validate() error {
	if !p.Kind.Valid() {
		return fmt.Errorf("%w: placement kind %d", errs.ErrInvalidArgument, p.Kind)
	}
	if err := p.Device.Validate(); err != nil {
		return fmt.Errorf("placement device: %w", err)
	}
	if p.Kind == PlacementHost && p.Device.Kind != DeviceKindCPU {
		return fmt.Errorf("%w: host placement requires a CPU device", errs.ErrInvalidArgument)
	}
	if p.Kind == PlacementDevice && p.Device.Kind == DeviceKindCPU {
		return fmt.Errorf("%w: device placement cannot name CPU", errs.ErrInvalidArgument)
	}
	return nil
}

func (p Placement) String() string { return p.Kind.String() + "@" + p.Device.String() }

// Ownership identifies who owns the bytes described by a buffer descriptor.
type Ownership uint8

const (
	OwnershipInvalid Ownership = iota
	OwnershipCaller
	OwnershipAdapter
)

// Valid reports whether the ownership value is declared.
func (o Ownership) Valid() bool { return o == OwnershipCaller || o == OwnershipAdapter }

func (o Ownership) String() string {
	switch o {
	case OwnershipCaller:
		return "caller"
	case OwnershipAdapter:
		return "adapter"
	default:
		return "invalid"
	}
}

// BufferDescriptor describes tensor bytes without exposing or retaining them.
// Host bytes are caller-owned; adapter-owned bytes are device-local.
type BufferDescriptor struct {
	Placement Placement
	Ownership Ownership
	Bytes     int64
}

// Validate checks placement, ownership and a non-negative byte count.
func (b BufferDescriptor) Validate() error {
	if err := b.Placement.Validate(); err != nil {
		return fmt.Errorf("buffer placement: %w", err)
	}
	if !b.Ownership.Valid() {
		return fmt.Errorf("%w: ownership %d", errs.ErrInvalidArgument, b.Ownership)
	}
	if b.Bytes < 0 {
		return fmt.Errorf("%w: negative buffer size %d", errs.ErrInvalidArgument, b.Bytes)
	}
	if b.Placement.Kind == PlacementHost && b.Ownership != OwnershipCaller {
		return fmt.Errorf("%w: host bytes must be caller-owned", errs.ErrInvalidArgument)
	}
	if b.Placement.Kind == PlacementDevice && b.Ownership != OwnershipAdapter {
		return fmt.Errorf("%w: device bytes must be adapter-owned", errs.ErrInvalidArgument)
	}
	return nil
}

// Buffer is an optional adapter-owned handle. Close releases only adapter
// resources; caller-owned host bytes remain owned by the caller.
type Buffer interface {
	Placement() Placement
	Bytes() int64
	Close() error
}
