package registry

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

const (
	// ContentAddressPrefix adalah prefix alamat artefak berbasis SHA-256.
	ContentAddressPrefix = "sha256:"
	// MaxCASBlobBytes adalah batas default blob CAS.
	MaxCASBlobBytes int64 = 64 << 20
)

// ContentAddress adalah alamat konten SHA-256 dalam bentuk "sha256:<hex>".
type ContentAddress string

// ParseContentAddress memvalidasi alamat konten.
func ParseContentAddress(value string) (ContentAddress, error) {
	if !strings.HasPrefix(value, ContentAddressPrefix) {
		return "", fmt.Errorf("%w: content address must start with %q", errs.ErrInvalidArgument, ContentAddressPrefix)
	}
	hexDigest := strings.TrimPrefix(value, ContentAddressPrefix)
	if err := validateDigest(hexDigest); err != nil {
		return "", fmt.Errorf("%w: invalid content address digest", errs.ErrInvalidArgument)
	}
	return ContentAddress(value), nil
}

func (a ContentAddress) Digest() string {
	return strings.TrimPrefix(string(a), ContentAddressPrefix)
}

// ContentAddress mengembalikan alamat konten deterministik dari entry.
// Alamat ini diturunkan dari ContentID (SHA-256 metadata+digest artefak) dan
// merupakan identitas integritas, bukan tanda tangan/auth.
func (e Entry) ContentAddress() (ContentAddress, error) {
	id, err := e.ContentID()
	if err != nil {
		return "", err
	}
	return ContentAddress(ContentAddressPrefix + id), nil
}

// CAS adalah content-addressed store lokal untuk blob artefak.
type CAS struct {
	root     string
	maxBytes int64
}

// NewCAS membuat CAS dengan root directory dan batas ukuran blob.
func NewCAS(root string, maxBytes int64) (*CAS, error) {
	if err := validateFilePath(root); err != nil {
		return nil, err
	}
	if maxBytes <= 0 {
		return nil, fmt.Errorf("%w: CAS max bytes must be positive", errs.ErrInvalidArgument)
	}
	abs, err := filepath.Abs(root)
	if err != nil {
		return nil, fmt.Errorf("resolve CAS root: %w", err)
	}
	if err := os.MkdirAll(abs, 0o755); err != nil {
		return nil, fmt.Errorf("create CAS root: %w", err)
	}
	resolved, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return nil, fmt.Errorf("resolve CAS root symlinks: %w", err)
	}
	return &CAS{root: resolved, maxBytes: maxBytes}, nil
}

func (c *CAS) blobPath(addr ContentAddress) (string, error) {
	d := addr.Digest()
	rel := filepath.Join("sha256", d[:2], d)
	abs := filepath.Join(c.root, rel)
	realRoot, err := filepath.EvalSymlinks(c.root)
	if err != nil {
		return "", err
	}
	realAbs := abs
	if resolved, err := filepath.EvalSymlinks(filepath.Dir(abs)); err == nil {
		realAbs = filepath.Join(resolved, filepath.Base(abs))
	}
	relPath, err := filepath.Rel(realRoot, realAbs)
	if err != nil || relPath == ".." || strings.HasPrefix(relPath, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("%w: CAS path escapes root", errs.ErrInvalidArgument)
	}
	return abs, nil
}

// Put menyalin blob dari reader ke CAS. Alamat dikembalikan dari hash konten.
// Jika blob dengan alamat sama sudah ada, isi diverifikasi dan tidak ditulis ulang.
func (c *CAS) Put(r io.Reader) (ContentAddress, int64, error) {
	if c == nil {
		return "", 0, fmt.Errorf("%w: nil CAS", errs.ErrInvalidArgument)
	}
	if r == nil {
		return "", 0, fmt.Errorf("%w: nil reader", errs.ErrInvalidArgument)
	}
	tmp, err := os.CreateTemp(c.root, ".cas-*.tmp")
	if err != nil {
		return "", 0, fmt.Errorf("create CAS temp: %w", err)
	}
	tmpName := tmp.Name()
	cleanup := func() { _ = tmp.Close(); _ = os.Remove(tmpName) }
	h := sha256.New()
	n, err := io.Copy(io.MultiWriter(tmp, h), io.LimitReader(r, c.maxBytes+1))
	if err != nil {
		cleanup()
		return "", 0, fmt.Errorf("read CAS blob: %w", err)
	}
	if n > c.maxBytes {
		cleanup()
		return "", 0, fmt.Errorf("%w: CAS blob exceeds %d bytes", errs.ErrInvalidArgument, c.maxBytes)
	}
	if err := tmp.Sync(); err != nil {
		cleanup()
		return "", 0, fmt.Errorf("sync CAS temp: %w", err)
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return "", 0, fmt.Errorf("close CAS temp: %w", err)
	}
	addr := ContentAddress(ContentAddressPrefix + hex.EncodeToString(h.Sum(nil)))
	path, err := c.blobPath(addr)
	if err != nil {
		_ = os.Remove(tmpName)
		return "", 0, err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		_ = os.Remove(tmpName)
		return "", 0, fmt.Errorf("create CAS dir: %w", err)
	}
	if _, err := os.Stat(path); err == nil {
		_ = os.Remove(tmpName)
		if err := c.Verify(addr); err != nil {
			return "", 0, err
		}
		return addr, n, nil
	} else if !errors.Is(err, os.ErrNotExist) {
		_ = os.Remove(tmpName)
		return "", 0, fmt.Errorf("stat CAS blob: %w", err)
	}
	if err := os.Rename(tmpName, path); err != nil {
		_ = os.Remove(tmpName)
		return "", 0, fmt.Errorf("commit CAS blob: %w", err)
	}
	return addr, n, nil
}

// PutFile menyimpan file lokal ke CAS.
func (c *CAS) PutFile(path string) (ContentAddress, int64, error) {
	if err := validateFilePath(path); err != nil {
		return "", 0, err
	}
	f, err := os.Open(path)
	if err != nil {
		return "", 0, fmt.Errorf("open CAS source: %w", err)
	}
	defer f.Close()
	return c.Put(f)
}

// Open membuka blob CAS setelah verifikasi alamat. Caller wajib menutup file.
func (c *CAS) Open(addr ContentAddress) (*os.File, error) {
	if c == nil {
		return nil, fmt.Errorf("%w: nil CAS", errs.ErrInvalidArgument)
	}
	addr, err := ParseContentAddress(string(addr))
	if err != nil {
		return nil, err
	}
	path, err := c.blobPath(addr)
	if err != nil {
		return nil, err
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open CAS blob: %w", err)
	}
	return f, nil
}

// Verify membaca blob dan memverifikasi hash serta batas ukuran.
func (c *CAS) Verify(addr ContentAddress) error {
	if c == nil {
		return fmt.Errorf("%w: nil CAS", errs.ErrInvalidArgument)
	}
	addr, err := ParseContentAddress(string(addr))
	if err != nil {
		return err
	}
	path, err := c.blobPath(addr)
	if err != nil {
		return err
	}
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("open CAS blob: %w", err)
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, io.LimitReader(f, c.maxBytes+1))
	if err != nil {
		return fmt.Errorf("read CAS blob: %w", err)
	}
	if n > c.maxBytes {
		return fmt.Errorf("%w: CAS blob exceeds %d bytes", errs.ErrInvalidArgument, c.maxBytes)
	}
	actual := ContentAddressPrefix + hex.EncodeToString(h.Sum(nil))
	if actual != string(addr) {
		return fmt.Errorf("%w: CAS digest mismatch for %s", errs.ErrInvalidArgument, addr)
	}
	return nil
}

// Has melaporkan apakah alamat ada dan valid.
func (c *CAS) Has(addr ContentAddress) (bool, error) {
	if c == nil {
		return false, fmt.Errorf("%w: nil CAS", errs.ErrInvalidArgument)
	}
	addr, err := ParseContentAddress(string(addr))
	if err != nil {
		return false, err
	}
	path, err := c.blobPath(addr)
	if err != nil {
		return false, err
	}
	_, err = os.Stat(path)
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, fmt.Errorf("stat CAS blob: %w", err)
	}
	return true, nil
}
