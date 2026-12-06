package training

import (
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/adhitiad/gotorch/src/errs"
)

// Save menyimpan checkpoint ke file secara atomic: tulis ke file sementara di
// direktori yang sama, lalu rename. Jika gagal, file sementara dibersihkan.
func (c *Checkpoint) Save(path string) error {
	if c == nil {
		return errs.ErrInvalidArgument
	}
	data, err := c.MarshalBinary()
	if err != nil {
		return err
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".checkpoint-*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	cleanup := func() {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
	}
	if _, err := tmp.Write(data); err != nil {
		cleanup()
		return err
	}
	if err := tmp.Sync(); err != nil {
		cleanup()
		return err
	}
	if err := tmp.Close(); err != nil {
		cleanup()
		return err
	}
	if err := os.Rename(tmpName, path); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	return nil
}

// Load membaca checkpoint dari file dan memvalidasi formatnya.
func Load(path string) (*Checkpoint, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return nil, err
	}
	if info.Size() > maxCheckpointFileBytes {
		return nil, fmt.Errorf("%w: checkpoint file exceeds %d bytes", errs.ErrInvalidArgument, maxCheckpointFileBytes)
	}
	data, err := io.ReadAll(io.LimitReader(file, maxCheckpointFileBytes+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > maxCheckpointFileBytes {
		return nil, fmt.Errorf("%w: checkpoint file exceeds %d bytes", errs.ErrInvalidArgument, maxCheckpointFileBytes)
	}
	c := &Checkpoint{}
	if err := c.UnmarshalBinary(data); err != nil {
		return nil, err
	}
	return c, nil
}
