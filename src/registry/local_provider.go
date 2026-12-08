package registry

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// LocalProvider adalah provider registry/artifact lokal berbasis filesystem.
// Metadata disimpan di file registry JSON; blob disimpan di CAS SHA-256.
// Semua path dibatasi ke root dan operasi tulis dipublikasikan secara atomik.
type LocalProvider struct {
	mu      sync.Mutex
	root    string
	regPath string
	casDir  string
	reg     *Registry
	cas     *CAS
	limits  Limits
}

// NewLocalProvider membuat provider lokal pada root. Direktori root dan CAS
// dibuat bila belum ada. Registry dimuat bila file ada; bila tidak, registry kosong.
func NewLocalProvider(root string, limits Limits) (*LocalProvider, error) {
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	if strings.TrimSpace(root) == "" || strings.ContainsRune(root, 0) {
		return nil, fmt.Errorf("%w: invalid local provider root", errs.ErrInvalidArgument)
	}
	abs, err := filepath.Abs(root)
	if err != nil {
		return nil, fmt.Errorf("resolve local provider root: %w", err)
	}
	if err := os.MkdirAll(abs, 0o755); err != nil {
		return nil, fmt.Errorf("create local provider root: %w", err)
	}
	realRoot, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return nil, fmt.Errorf("resolve local provider root symlinks: %w", err)
	}
	casDir := filepath.Join(realRoot, "cas")
	cas, err := NewCAS(casDir, MaxCASBlobBytes)
	if err != nil {
		return nil, err
	}
	regPath := filepath.Join(realRoot, DefaultFileName)
	reg, err := ReadFile(regPath, limits)
	if err != nil {
		if !errorsIsNotExist(err) {
			return nil, err
		}
		reg = NewRegistry()
	}
	return &LocalProvider{root: realRoot, regPath: regPath, casDir: casDir, reg: reg, cas: cas, limits: limits}, nil
}

// Root mengembalikan root direktori provider.
func (p *LocalProvider) Root() string { return p.root }

// RegistryPath mengembalikan path file metadata registry.
func (p *LocalProvider) RegistryPath() string { return p.regPath }

// CASDir mengembalikan direktori CAS.
func (p *LocalProvider) CASDir() string { return p.casDir }

// Store mengembalikan ArtifactStore yang dibatasi ke CAS lokal.
func (p *LocalProvider) Store() ArtifactStore { return &localArtifactStore{p: p} }

// Lookup mengembalikan entry berdasarkan nama.
func (p *LocalProvider) Lookup(ctx context.Context, name string) (Entry, bool, error) {
	if err := checkContext(ctx); err != nil {
		return Entry{}, false, err
	}
	if p == nil {
		return Entry{}, false, fmt.Errorf("%w: nil local provider", errs.ErrInvalidArgument)
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	e, ok := p.reg.Lookup(name)
	return e, ok, nil
}

// Resolve mengembalikan entry berdasarkan nama/alias/name@revision.
func (p *LocalProvider) Resolve(ctx context.Context, ref string) (Entry, bool, error) {
	if err := checkContext(ctx); err != nil {
		return Entry{}, false, err
	}
	if p == nil {
		return Entry{}, false, fmt.Errorf("%w: nil local provider", errs.ErrInvalidArgument)
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	e, ok := p.reg.Resolve(ref)
	return e, ok, nil
}

// List mengembalikan semua entry.
func (p *LocalProvider) List(ctx context.Context) ([]Entry, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if p == nil {
		return nil, fmt.Errorf("%w: nil local provider", errs.ErrInvalidArgument)
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.reg.Entries(), nil
}

// Publish memvalidasi dan mempublikasikan entry secara atomik.
func (p *LocalProvider) Publish(ctx context.Context, entry Entry) error {
	if err := checkContext(ctx); err != nil {
		return err
	}
	if p == nil {
		return fmt.Errorf("%w: nil local provider", errs.ErrInvalidArgument)
	}
	if err := entry.Validate(); err != nil {
		return err
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if err := p.reg.Add(entry); err != nil {
		return err
	}
	if err := WriteFile(p.regPath, p.reg, p.limits); err != nil {
		// rollback in-memory add best-effort by reloading from disk if present
		if disk, rerr := ReadFile(p.regPath, p.limits); rerr == nil {
			p.reg = disk
		} else {
			// rebuild without last entry
			rebuilt := NewRegistry()
			for _, e := range p.reg.Entries() {
				if e.Name == entry.Name {
					continue
				}
				_ = rebuilt.Add(e)
			}
			p.reg = rebuilt
		}
		return err
	}
	return nil
}

func checkContext(ctx context.Context) error {
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	return ctx.Err()
}

func errorsIsNotExist(err error) bool {
	return err != nil && (errors.Is(err, fs.ErrNotExist) || os.IsNotExist(err))
}

type localArtifactStore struct{ p *LocalProvider }

func (s *localArtifactStore) Put(ctx context.Context, r io.Reader) (ContentAddress, int64, error) {
	if err := checkContext(ctx); err != nil {
		return "", 0, err
	}
	if s == nil || s.p == nil {
		return "", 0, fmt.Errorf("%w: nil local artifact store", errs.ErrInvalidArgument)
	}
	if r == nil {
		return "", 0, fmt.Errorf("%w: nil reader", errs.ErrInvalidArgument)
	}
	s.p.mu.Lock()
	defer s.p.mu.Unlock()
	return s.p.cas.Put(r)
}

func (s *localArtifactStore) Open(ctx context.Context, addr ContentAddress) (io.ReadCloser, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if s == nil || s.p == nil {
		return nil, fmt.Errorf("%w: nil local artifact store", errs.ErrInvalidArgument)
	}
	s.p.mu.Lock()
	cas := s.p.cas
	s.p.mu.Unlock()
	// Verify before returning handle; CAS.Open also validates address but verify
	// ensures digest/integrity before caller reads.
	if err := cas.Verify(addr); err != nil {
		return nil, err
	}
	return cas.Open(addr)
}

func (s *localArtifactStore) Verify(ctx context.Context, addr ContentAddress) error {
	if err := checkContext(ctx); err != nil {
		return err
	}
	if s == nil || s.p == nil {
		return fmt.Errorf("%w: nil local artifact store", errs.ErrInvalidArgument)
	}
	s.p.mu.Lock()
	cas := s.p.cas
	s.p.mu.Unlock()
	return cas.Verify(addr)
}

func (s *localArtifactStore) Has(ctx context.Context, addr ContentAddress) (bool, error) {
	if err := checkContext(ctx); err != nil {
		return false, err
	}
	if s == nil || s.p == nil {
		return false, fmt.Errorf("%w: nil local artifact store", errs.ErrInvalidArgument)
	}
	s.p.mu.Lock()
	cas := s.p.cas
	s.p.mu.Unlock()
	return cas.Has(addr)
}

// ImportLocalFile menyalin file lokal ke CAS provider dengan path yang divalidasi
// berada di bawah root provider. Ini adalah jalur import lokal minimal (T19.2).
func (p *LocalProvider) ImportLocalFile(ctx context.Context, relPath string) (ContentAddress, int64, error) {
	if err := checkContext(ctx); err != nil {
		return "", 0, err
	}
	if p == nil {
		return "", 0, fmt.Errorf("%w: nil local provider", errs.ErrInvalidArgument)
	}
	if err := validateRelativePath(relPath, MaxPathBytes, "import path"); err != nil {
		return "", 0, err
	}
	abs, err := containedPath(p.root, relPath)
	if err != nil {
		return "", 0, err
	}
	f, err := os.Open(abs)
	if err != nil {
		return "", 0, fmt.Errorf("open local import file: %w", err)
	}
	defer f.Close()
	return p.Store().Put(ctx, f)
}

// ResolveArtifactPath meresolusikan path relatif artefak secara aman di bawah root.
func (p *LocalProvider) ResolveArtifactPath(relPath string) (string, error) {
	if p == nil {
		return "", fmt.Errorf("%w: nil local provider", errs.ErrInvalidArgument)
	}
	if err := validateRelativePath(relPath, MaxPathBytes, "artifact path"); err != nil {
		return "", err
	}
	return containedPath(p.root, relPath)
}
