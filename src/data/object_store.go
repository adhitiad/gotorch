package data

import (
	"context"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// ObjectStore adalah adaptor penyimpanan blob/object pluggable: Open
// mengembalikan isi satu objek menurut kunci. Interface ini sengaja kecil
// agar backend lokal, memori (test), atau remote dapat dipasang tanpa
// dependensi cloud wajib di core. Kunci diperlakukan sebagai nama relatif
// bergaya slash ('/'); implementasi yang memetakan kunci ke filesystem
// wajib menolak traversal keluar dari root-nya.
type ObjectStore interface {
	Open(ctx context.Context, key string) (io.ReadCloser, error)
}

// LocalObjectStore adalah ObjectStore read-only di atas direktori lokal.
// Kunci absolut, bervolume (Windows), mengandung backslash, atau yang
// lolos dari root setelah pembersihan ditolak.
type LocalObjectStore struct {
	root string
}

var _ ObjectStore = (*LocalObjectStore)(nil)

// NewLocalObjectStore membentuk store dengan root direktori yang harus ada.
func NewLocalObjectStore(root string) (*LocalObjectStore, error) {
	if strings.TrimSpace(root) == "" {
		return nil, fmt.Errorf("%w: empty object store root", errs.ErrInvalidArgument)
	}
	info, err := os.Stat(root)
	if err != nil {
		return nil, fmt.Errorf("%w: stat object store root %q: %w", errs.ErrInvalidArgument, root, err)
	}
	if !info.IsDir() {
		return nil, fmt.Errorf("%w: object store root %q is not a directory", errs.ErrInvalidArgument, root)
	}
	abs, err := filepath.Abs(root)
	if err != nil {
		return nil, fmt.Errorf("%w: absolute object store root %q: %w", errs.ErrInvalidArgument, root, err)
	}
	return &LocalObjectStore{root: filepath.Clean(abs)}, nil
}

// Open membuka satu objek di bawah root. Kunci harus relatif, tidak absolut,
// tidak bervolume, tidak mengandung backslash atau NUL, dan setelah
// dibersihkan tidak boleh lolos dari root. Direktori ditolak.
func (s *LocalObjectStore) Open(ctx context.Context, key string) (io.ReadCloser, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if s == nil {
		return nil, fmt.Errorf("%w: nil local object store", errs.ErrInvalidState)
	}
	if err := validateObjectKey(key); err != nil {
		return nil, err
	}
	cleaned := path.Clean(key)
	full := filepath.Join(s.root, filepath.FromSlash(cleaned))
	rel, err := filepath.Rel(s.root, full)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return nil, fmt.Errorf("%w: object key %q escapes store root", errs.ErrInvalidArgument, key)
	}
	// Resolusi symlink (bug-hunt C2): kontainmen leksikal saja lolos
	// untuk symlink di dalam root yang menunjuk keluar. Evaluasi
	// root dan target lalu periksa ulang kontainmen pada jalur
	// teresolusi; root yang sendiri symlink tetap berfungsi karena
	// pembandingnya adalah root yang teresolusi.
	resolvedRoot, err := filepath.EvalSymlinks(s.root)
	if err != nil {
		return nil, fmt.Errorf("%w: open object %q: %w", errs.ErrInvalidArgument, key, err)
	}
	resolvedFull, err := filepath.EvalSymlinks(full)
	if err != nil {
		return nil, fmt.Errorf("%w: open object %q: %w", errs.ErrInvalidArgument, key, err)
	}
	rel, err = filepath.Rel(resolvedRoot, resolvedFull)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return nil, fmt.Errorf("%w: object key %q escapes store root via symlink", errs.ErrInvalidArgument, key)
	}
	full = resolvedFull
	info, err := os.Stat(full)
	if err != nil {
		return nil, fmt.Errorf("%w: open object %q: %w", errs.ErrInvalidArgument, key, err)
	}
	if info.IsDir() {
		return nil, fmt.Errorf("%w: object %q is a directory", errs.ErrInvalidArgument, key)
	}
	file, err := os.Open(full)
	if err != nil {
		return nil, fmt.Errorf("%w: open object %q: %w", errs.ErrInvalidArgument, key, err)
	}
	return file, nil
}

func validateObjectKey(key string) error {
	if key == "" {
		return fmt.Errorf("%w: empty object key", errs.ErrInvalidArgument)
	}
	if strings.ContainsRune(key, 0) {
		return fmt.Errorf("%w: object key contains NUL", errs.ErrInvalidArgument)
	}
	if strings.Contains(key, "\\") {
		return fmt.Errorf("%w: object key %q must use forward slashes", errs.ErrInvalidArgument, key)
	}
	if path.IsAbs(key) || filepath.IsAbs(key) || filepath.VolumeName(key) != "" {
		return fmt.Errorf("%w: object key %q must be relative", errs.ErrInvalidArgument, key)
	}
	cleaned := path.Clean(key)
	if cleaned == "." || cleaned == ".." || strings.HasPrefix(cleaned, "../") {
		return fmt.Errorf("%w: object key %q escapes store root", errs.ErrInvalidArgument, key)
	}
	return nil
}

// NewJSONLSourceFromObject membuka objek dari store sebagai sumber JSONL.
// Sumber menutup pembaca objek saat Close.
func NewJSONLSourceFromObject(ctx context.Context, store ObjectStore, key string) (*JSONLSource, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if isNil(store) {
		return nil, fmt.Errorf("%w: nil object store", errs.ErrInvalidArgument)
	}
	rc, err := store.Open(ctx, key)
	if err != nil {
		return nil, err
	}
	if rc == nil {
		return nil, fmt.Errorf("%w: object store returned nil reader for %q", errs.ErrInvalidState, key)
	}
	return newJSONLSourceFromReader(rc, rc, nil), nil
}

// NewCSVSourceFromObject membuka objek dari store sebagai sumber CSV.
// Sumber menutup pembaca objek saat Close.
func NewCSVSourceFromObject(ctx context.Context, store ObjectStore, key string) (*CSVSource, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if isNil(store) {
		return nil, fmt.Errorf("%w: nil object store", errs.ErrInvalidArgument)
	}
	rc, err := store.Open(ctx, key)
	if err != nil {
		return nil, err
	}
	if rc == nil {
		return nil, fmt.Errorf("%w: object store returned nil reader for %q", errs.ErrInvalidState, key)
	}
	return newCSVSourceFromReader(rc, rc, nil)
}
