package data

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// SaveManifest menulis manifest tervalidasi sebagai JSON.
func SaveManifest(path string, manifest DatasetManifest) error {
	if err := manifest.Validate(); err != nil {
		return err
	}
	data, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		return fmt.Errorf("encode manifest: %w", err)
	}
	data = append(data, '\n')
	// Tulis ke file temp unik di direktori yang sama (bukan nama tetap
	// path+".tmp" yang dapat diikuti symlink), lalu rename. Rename
	// gagal tidak lagi menghapus manifest asli lebih dulu.
	dir := filepath.Dir(path)
	tmpFile, err := os.CreateTemp(dir, ".manifest-*.tmp")
	if err != nil {
		return fmt.Errorf("write manifest temp: %w", err)
	}
	tmp := tmpFile.Name()
	defer os.Remove(tmp)
	if _, err := tmpFile.Write(data); err != nil {
		_ = tmpFile.Close()
		return fmt.Errorf("write manifest temp %q: %w", tmp, err)
	}
	if err := tmpFile.Close(); err != nil {
		return fmt.Errorf("write manifest temp %q: %w", tmp, err)
	}
	if err := os.Rename(tmp, path); err != nil {
		return fmt.Errorf("rename manifest %q: %w", path, err)
	}
	return nil
}

// VerifySHA256 memverifikasi bahwa isi reader cocok dengan checksum SHA-256.
func VerifySHA256(r io.Reader, expected ManifestChecksum, maxBytes int64) error {
	if err := expected.Validate(); err != nil {
		return err
	}
	if maxBytes < 0 {
		return fmt.Errorf("%w: negative max bytes", errs.ErrInvalidArgument)
	}
	h := sha256.New()
	var n int64
	var err error
	if maxBytes > 0 {
		n, err = io.Copy(h, io.LimitReader(r, maxBytes+1))
	} else {
		n, err = io.Copy(h, r)
	}
	if err != nil {
		return fmt.Errorf("read checksum payload: %w", err)
	}
	if maxBytes > 0 && n > maxBytes {
		return fmt.Errorf("%w: payload exceeds max size %d bytes", errs.ErrInvalidArgument, maxBytes)
	}
	got := hex.EncodeToString(h.Sum(nil))
	want := strings.ToLower(strings.TrimSpace(expected.Value))
	if got != want {
		return fmt.Errorf("%w: sha256 mismatch: got %s want %s", errs.ErrInvalidArgument, got, want)
	}
	return nil
}

func filepathBaseName(path string) string {
	// local helper to avoid importing filepath in this file for one use.
	path = strings.ReplaceAll(path, "\\", "/")
	if i := strings.LastIndex(path, "/"); i >= 0 {
		return path[i+1:]
	}
	return path
}
