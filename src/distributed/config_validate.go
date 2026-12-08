package distributed

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
)

// Validate memastikan konfigurasi sinkronisasi gradien valid. Nilai nol pada
// PostScale berarti 1 dan tetap valid; nilai negatif atau non-finite ditolak.
func (c GradientSyncConfig) Validate() error {
	if math.IsNaN(c.PostScale) || math.IsInf(c.PostScale, 0) || c.PostScale < 0 {
		return fmt.Errorf("%w: gradient post scale %g is invalid", errs.ErrInvalidArgument, c.PostScale)
	}
	return nil
}

// withDefaultLimits mengisi batas resource default bila seluruh batas nol.
func (c NetworkCollectiveConfig) withDefaultLimits() NetworkCollectiveConfig {
	if c.Limits.MaxMessageSize == 0 && c.Limits.MaxTensorBytes == 0 && c.Limits.MaxWorldSize == 0 {
		c.Limits = DefaultResourceLimits()
	}
	return c
}

// Validate memeriksa identitas world, daftar worker, batas resource, dan
// transport engine kolektif jaringan. Nilai nol pada Limits berarti default.
// Validate bersifat murni: ia tidak membuat listener maupun koneksi.
func (c NetworkCollectiveConfig) Validate() error {
	c = c.withDefaultLimits()
	if c.Transport == nil {
		return fmt.Errorf("%w: collective transport must not be nil", errs.ErrInvalidArgument)
	}
	if err := c.Limits.Validate(); err != nil {
		return fmt.Errorf("collective limits: %w", err)
	}
	if c.Limits.MaxMessageSize <= collectiveHeaderBytes {
		return fmt.Errorf("%w: max message size must exceed collective header", errs.ErrInvalidArgument)
	}
	// Header wire membawa TotalBytes sebagai uint32; batas yang lebih besar
	// akan terpotong sebelum validasi pengirim.
	if c.Limits.MaxTensorBytes > math.MaxUint32 {
		return fmt.Errorf("%w: max tensor bytes %d exceeds wire limit %d", errs.ErrInvalidArgument, c.Limits.MaxTensorBytes, uint64(math.MaxUint32))
	}
	if err := validateIDString(string(c.RunID), "run ID"); err != nil {
		return err
	}
	if c.WorldSize == 0 || c.Rank >= c.WorldSize {
		return fmt.Errorf("%w: rank %d must be less than non-zero world size %d", errs.ErrInvalidDistributedID, c.Rank, c.WorldSize)
	}
	if uint64(len(c.Workers)) != uint64(c.WorldSize) {
		return fmt.Errorf("%w: got %d workers for world size %d", errs.ErrInvalidDistributedID, len(c.Workers), c.WorldSize)
	}
	members := make([]Identity, c.WorldSize)
	for rank, worker := range c.Workers {
		members[rank] = Identity{
			RunID:     string(c.RunID),
			WorkerID:  string(worker),
			Rank:      uint32(rank),
			WorldSize: c.WorldSize,
			Epoch:     c.Epoch,
		}
	}
	if err := ValidateMembership(members); err != nil {
		return err
	}
	if c.WorldSize > c.Limits.MaxWorldSize {
		return fmt.Errorf("%w: world size %d exceeds limit %d", errs.ErrInvalidDistributedID, c.WorldSize, c.Limits.MaxWorldSize)
	}
	if c.Workers[c.Rank] != c.Self {
		return fmt.Errorf("%w: self %q does not match worker at rank %d (%q)", errs.ErrInvalidDistributedID, c.Self, c.Rank, c.Workers[c.Rank])
	}
	return nil
}

// Validate memeriksa konfigurasi transport TCP sebelum listener dibuat.
// Validasi ini murni: alamat listen tidak dibuka dan koneksi tidak dibuat.
func (c TCPTransportConfig) Validate() error {
	if c.Self == "" {
		return fmt.Errorf("%w: self worker ID must not be empty", errs.ErrInvalidArgument)
	}
	if c.Listen == "" {
		return fmt.Errorf("%w: listen address must not be empty", errs.ErrInvalidArgument)
	}
	if err := validateTransportSecurity(c); err != nil {
		return err
	}
	for id, addr := range c.Peers {
		if id == "" || addr == "" {
			return fmt.Errorf("%w: peer id and address must not be empty", errs.ErrInvalidArgument)
		}
	}
	if c.MaxInboundConnections < 0 {
		return fmt.Errorf("%w: max inbound connections must not be negative", errs.ErrInvalidArgument)
	}
	if _, err := normalizeTransportRetry(c.Retry); err != nil {
		return err
	}
	return nil
}
