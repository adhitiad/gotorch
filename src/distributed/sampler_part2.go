package distributed

import (
	"encoding/hex"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// SetSamplerState menyematkan state sampler terenkode (misalnya hasil
// DistributedSampler.MarshalState) ke metadata checkpoint sebagai hex.
func (c *DistributedCheckpoint) SetSamplerState(state []byte) error {
	if c == nil {
		return fmt.Errorf("%w: nil distributed checkpoint", errs.ErrInvalidArgument)
	}
	if len(state) > maxSamplerStateMetadataBytes {
		return fmt.Errorf("%w: sampler state %d bytes exceeds %d", errs.ErrInvalidArgument, len(state), maxSamplerStateMetadataBytes)
	}
	if c.Metadata == nil {
		c.Metadata = make(map[string]string)
	}
	c.Metadata[SamplerStateMetadataKey] = hex.EncodeToString(state)
	return nil
}

// SamplerState mengembalikan state sampler yang disematkan, atau nil tanpa
// error bila checkpoint tidak membawanya.
func (c *DistributedCheckpoint) SamplerState() ([]byte, error) {
	if c == nil {
		return nil, fmt.Errorf("%w: nil distributed checkpoint", errs.ErrInvalidArgument)
	}
	encoded, ok := c.Metadata[SamplerStateMetadataKey]
	if !ok {
		return nil, nil
	}
	decoded, err := hex.DecodeString(encoded)
	if err != nil {
		return nil, fmt.Errorf("%w: sampler state metadata: %v", errs.ErrInvalidSerialization, err)
	}
	if len(decoded) > maxSamplerStateMetadataBytes {
		return nil, fmt.Errorf("%w: sampler state %d bytes exceeds %d", errs.ErrInvalidSerialization, len(decoded), maxSamplerStateMetadataBytes)
	}
	return decoded, nil
}
