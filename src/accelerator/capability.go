package accelerator

import (
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// Capability is one device property a caller may require. It is a feature
// flag, not an operator guarantee; the operator matrix is defined separately.
type Capability uint32

const (
	CapabilityFP16 Capability = 1 << iota
	CapabilityBF16
	CapabilityInt8
	CapabilityInt4
	CapabilityTensorCore
	CapabilityMatrixMultiply
	CapabilityConvolution
)

const capabilityMask = CapabilityFP16 | CapabilityBF16 | CapabilityInt8 |
	CapabilityInt4 | CapabilityTensorCore | CapabilityMatrixMultiply | CapabilityConvolution

var capabilityNames = [...]struct {
	bit  Capability
	name string
}{
	{CapabilityFP16, "fp16"},
	{CapabilityBF16, "bf16"},
	{CapabilityInt8, "int8"},
	{CapabilityInt4, "int4"},
	{CapabilityTensorCore, "tensor-core"},
	{CapabilityMatrixMultiply, "matmul"},
	{CapabilityConvolution, "conv"},
}

// Valid reports whether exactly one declared capability is set.
func (c Capability) Valid() bool { return c != 0 && c&^capabilityMask == 0 }

func (c Capability) String() string {
	for _, item := range capabilityNames {
		if c == item.bit {
			return item.name
		}
	}
	return "unknown"
}

// Capabilities is an immutable-by-value set of declared capability bits. Zero
// is valid and means that the caller requires no additional device feature.
type Capabilities uint32

// Valid rejects undeclared capability bits.
func (c Capabilities) Valid() bool { return uint32(c)&^uint32(capabilityMask) == 0 }

// Has reports whether one declared capability is present.
func (c Capabilities) Has(bit Capability) bool {
	return bit.Valid() && c&Capabilities(bit) != 0
}

// Contains reports whether every required capability is present.
func (c Capabilities) Contains(required Capabilities) bool {
	return required.Valid() && c&required == required
}

func (c Capabilities) String() string {
	if c == 0 {
		return "none"
	}
	names := make([]string, 0, len(capabilityNames))
	for _, item := range capabilityNames {
		if c.Has(item.bit) {
			names = append(names, item.name)
		}
	}
	return strings.Join(names, ",")
}

// NewCapabilities builds a validated capability set.
func NewCapabilities(bits ...Capability) (Capabilities, error) {
	var set Capabilities
	for _, bit := range bits {
		if !bit.Valid() {
			return 0, fmt.Errorf("%w: capability %d", errs.ErrInvalidArgument, bit)
		}
		set |= Capabilities(bit)
	}
	return set, nil
}
