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
	"github.com/adhitiad/gotorch/src/identity"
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
	// pendingImports menandai direktori final import yang sudah
	// di-rename tetapi Publish-nya belum selesai, agar GC tidak
	// menghapusnya sebagai direktori tak tereferensi.
	pendingImports map[string]struct{}
}

func (p *LocalProvider) markPendingImport(rel string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.pendingImports == nil {
		p.pendingImports = map[string]struct{}{}
	}
	p.pendingImports[rel] = struct{}{}
}

func (p *LocalProvider) clearPendingImport(rel string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	delete(p.pendingImports, rel)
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

// Lookup mengembalikan entry berdasarkan nama dengan penegakan
// tenant owner dari principal di konteks (T22.4).
func (p *LocalProvider) Lookup(ctx context.Context, name string) (Entry, bool, error) {
	if err := checkContext(ctx); err != nil {
		return Entry{}, false, err
	}
	if p == nil {
		return Entry{}, false, fmt.Errorf("%w: nil local provider", errs.ErrInvalidArgument)
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.reg.LookupContext(ctx, name)
}

// Resolve mengembalikan entry berdasarkan nama/alias/name@revision
// dengan penegakan tenant owner yang sama seperti Lookup.
func (p *LocalProvider) Resolve(ctx context.Context, ref string) (Entry, bool, error) {
	if err := checkContext(ctx); err != nil {
		return Entry{}, false, err
	}
	if p == nil {
		return Entry{}, false, fmt.Errorf("%w: nil local provider", errs.ErrInvalidArgument)
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.reg.ResolveContext(ctx, ref)
}

// List mengembalikan entry yang boleh dilihat principal di
// konteks: semua entry pada mode lokal tanpa principal, atau
// entry tanpa owner ditambah milik tenant principal.
func (p *LocalProvider) List(ctx context.Context) ([]Entry, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if p == nil {
		return nil, fmt.Errorf("%w: nil local provider", errs.ErrInvalidArgument)
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.reg.EntriesContext(ctx)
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
	principal, present, err := principalIfPresent(ctx)
	if err != nil {
		return err
	}
	if present {
		if entry.Owner == nil {
			if !principal.TenantID.IsZero() {
				owner := identity.ResourceOwner{TenantID: principal.TenantID}
				entry.Owner = &owner
			}
		} else if !entry.Owner.MatchesPrincipal(principal) {
			return fmt.Errorf("%w: model entry belongs to another tenant", errs.ErrTenantMismatch)
		}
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

// RemoveTenant menghapus semua entry milik satu tenant sebagai
// bagian offboarding tenant (T22.4). Operasi destruktif ini selalu
// menuntut principal: principal tenant itu sendiri atau pemegang
// role admin. Penghapusan dipersistensikan atomik; kegagalan tulis
// memuat ulang registry dari disk.
func (p *LocalProvider) RemoveTenant(ctx context.Context, tenant identity.TenantID) (int, error) {
	if err := checkContext(ctx); err != nil {
		return 0, err
	}
	if p == nil {
		return 0, fmt.Errorf("%w: nil local provider", errs.ErrInvalidArgument)
	}
	if err := tenant.Validate(); err != nil {
		return 0, err
	}
	principal, err := identity.RequirePrincipal(ctx)
	if err != nil {
		return 0, err
	}
	if principal.TenantID != tenant && !principal.HasRole(identity.RoleAdmin) {
		return 0, fmt.Errorf("%w: tenant removal requires the tenant principal or an admin", errs.ErrUnauthorized)
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	removed := p.reg.RemoveByTenant(tenant)
	if removed == 0 {
		return 0, nil
	}
	if err := WriteFile(p.regPath, p.reg, p.limits); err != nil {
		if disk, rerr := ReadFile(p.regPath, p.limits); rerr == nil {
			p.reg = disk
		}
		return 0, err
	}
	return removed, nil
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

// ctxReader membungkus reader dengan pemeriksaan ctx di setiap Read
// agar copy CAS yang terblokir pada reader yang lambat dapat dibatalkan
// lewat ctx (io.Copy di CAS tidak mengenal konteks).
type ctxReader struct {
	ctx context.Context
	r   io.Reader
}

func (c *ctxReader) Read(p []byte) (int, error) {
	if err := c.ctx.Err(); err != nil {
		return 0, err
	}
	return c.r.Read(p)
}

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
	// CAS copy dapat memblokir selama reader mengalir; jangan pegang
	// p.mu selama itu, atau semua operasi provider lain ikut terhenti
	// dan cancellation tidak dapat membebaskannya.
	s.p.mu.Lock()
	cas := s.p.cas
	s.p.mu.Unlock()
	if cas == nil {
		return "", 0, fmt.Errorf("%w: nil content store", errs.ErrInvalidState)
	}
	return cas.Put(&ctxReader{ctx: ctx, r: r})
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
