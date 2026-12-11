package registry

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
)

// ReadFile membaca registry dari path. Jalur berkas tidak dibatasi ke direktori
// tertentu; isi berkas tetap sepenuhnya divalidasi.
func ReadFile(path string, limits Limits) (*Registry, error) {
	if err := validateFilePath(path); err != nil {
		return nil, err
	}
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("read model registry: %w", err)
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return nil, fmt.Errorf("read model registry: %w", err)
	}
	if info.Size() > limits.FileMaxBytes {
		return nil, &interop.ResourceLimitError{Limit: "registry_file_bytes", Actual: info.Size(), Allowed: limits.FileMaxBytes}
	}
	data, err := io.ReadAll(io.LimitReader(file, limits.FileMaxBytes+1))
	if err != nil {
		return nil, fmt.Errorf("read model registry: %w", err)
	}
	return Parse(data, limits)
}

// WriteFile menulis registry setelah seluruh isi divalidasi secara atomic:
// tulis ke file sementara di direktori yang sama, sync, lalu rename. Jika
// gagal di tengah jalan, berkas tujuan yang sudah ada tetap utuh.
func WriteFile(path string, reg *Registry, limits Limits) error {
	if err := validateFilePath(path); err != nil {
		return err
	}
	if err := limits.Validate(); err != nil {
		return err
	}
	if reg == nil {
		return fmt.Errorf("%w: nil model registry", errs.ErrInvalidArgument)
	}
	entries := reg.Entries()
	if len(entries) > MaxEntries {
		return fmt.Errorf("%w: model registry limit %d exceeded", errs.ErrInvalidArgument, MaxEntries)
	}
	data, err := json.MarshalIndent(registryFile{SchemaVersion: SchemaVersion, Entries: entries}, "", "  ")
	if err != nil {
		return fmt.Errorf("encode model registry: %w", err)
	}
	data = append(data, '\n')
	if int64(len(data)) > limits.FileMaxBytes {
		return fmt.Errorf("%w: encoded registry exceeds %d bytes", errs.ErrInvalidArgument, limits.FileMaxBytes)
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".registry-*.tmp")
	if err != nil {
		return fmt.Errorf("create model registry temp: %w", err)
	}
	tmpName := tmp.Name()
	cleanup := func() {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
	}
	if _, err := tmp.Write(data); err != nil {
		cleanup()
		return fmt.Errorf("write model registry temp: %w", err)
	}
	if err := tmp.Sync(); err != nil {
		cleanup()
		return fmt.Errorf("sync model registry temp: %w", err)
	}
	if err := tmp.Close(); err != nil {
		cleanup()
		return fmt.Errorf("close model registry temp: %w", err)
	}
	if err := os.Rename(tmpName, path); err != nil {
		_ = os.Remove(tmpName)
		return fmt.Errorf("rename model registry: %w", err)
	}
	return nil
}
