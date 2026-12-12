package data

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// ManifestResolver mengambil manifest dataset berdasarkan nama dan versi.
// Implementasi bisa lokal, berbasis object store, atau adapter hub opsional.
type ManifestResolver interface {
	ResolveManifest(ctx context.Context, name, version string) (DatasetManifest, error)
}

// ManifestLister mendaftarkan manifest yang tersedia.
type ManifestLister interface {
	ListManifests(ctx context.Context) ([]DatasetIdentity, error)
}

// DatasetCatalog adalah gabungan resolver + lister lokal.
type DatasetCatalog interface {
	ManifestResolver
	ManifestLister
}

// LocalDatasetCatalog menyimpan manifest sebagai file JSON di direktori lokal.
// Layout: <root>/<name>/<version>.manifest.json
type LocalDatasetCatalog struct {
	root     string
	maxBytes int64
	mu       sync.RWMutex
}

var _ DatasetCatalog = (*LocalDatasetCatalog)(nil)

// NewLocalDatasetCatalog membuat katalog lokal. Root harus direktori yang ada.
func NewLocalDatasetCatalog(root string) (*LocalDatasetCatalog, error) {
	if strings.TrimSpace(root) == "" {
		return nil, fmt.Errorf("%w: empty catalog root", errs.ErrInvalidArgument)
	}
	info, err := os.Stat(root)
	if err != nil {
		return nil, fmt.Errorf("%w: stat catalog root %q: %w", errs.ErrInvalidArgument, root, err)
	}
	if !info.IsDir() {
		return nil, fmt.Errorf("%w: catalog root %q is not a directory", errs.ErrInvalidArgument, root)
	}
	abs, err := filepath.Abs(root)
	if err != nil {
		return nil, fmt.Errorf("%w: absolute catalog root %q: %w", errs.ErrInvalidArgument, root, err)
	}
	return &LocalDatasetCatalog{root: filepath.Clean(abs), maxBytes: DefaultMaxManifestBytes}, nil
}

// SetMaxManifestBytes mengatur batas baca manifest (<=0 memakai default).
func (c *LocalDatasetCatalog) SetMaxManifestBytes(n int64) {
	c.mu.Lock()
	if n <= 0 {
		n = DefaultMaxManifestBytes
	}
	c.maxBytes = n
	c.mu.Unlock()
}

func (c *LocalDatasetCatalog) maxManifestBytes() int64 {
	c.mu.RLock()
	n := c.maxBytes
	c.mu.RUnlock()
	if n <= 0 {
		return DefaultMaxManifestBytes
	}
	return n
}

// Put memvalidasi lalu menyimpan manifest ke katalog.
func (c *LocalDatasetCatalog) Put(ctx context.Context, manifest DatasetManifest) error {
	if err := checkContext(ctx); err != nil {
		return err
	}
	if c == nil {
		return fmt.Errorf("%w: nil catalog", errs.ErrInvalidState)
	}
	if err := manifest.Validate(); err != nil {
		return err
	}
	path, err := c.manifestPath(manifest.Name, manifest.Version)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o750); err != nil {
		return fmt.Errorf("create catalog dir: %w", err)
	}
	return SaveManifest(path, manifest)
}

// ResolveManifest membaca manifest dari katalog lokal.
func (c *LocalDatasetCatalog) ResolveManifest(ctx context.Context, name, version string) (DatasetManifest, error) {
	if err := checkContext(ctx); err != nil {
		return DatasetManifest{}, err
	}
	if c == nil {
		return DatasetManifest{}, fmt.Errorf("%w: nil catalog", errs.ErrInvalidState)
	}
	path, err := c.manifestPath(name, version)
	if err != nil {
		return DatasetManifest{}, err
	}
	return LoadManifest(path, c.maxManifestBytes())
}

// ListManifests mengembalikan identitas manifest yang tersedia secara terurut.
func (c *LocalDatasetCatalog) ListManifests(ctx context.Context) ([]DatasetIdentity, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if c == nil {
		return nil, fmt.Errorf("%w: nil catalog", errs.ErrInvalidState)
	}
	entries, err := os.ReadDir(c.root)
	if err != nil {
		return nil, fmt.Errorf("list catalog: %w", err)
	}
	var out []DatasetIdentity
	for _, entry := range entries {
		if err := checkContext(ctx); err != nil {
			return nil, err
		}
		if !entry.IsDir() {
			continue
		}
		name := entry.Name()
		if validateManifestName(name) != nil {
			continue
		}
		versions, err := os.ReadDir(filepath.Join(c.root, name))
		if err != nil {
			return nil, fmt.Errorf("list catalog versions for %q: %w", name, err)
		}
		for _, vf := range versions {
			if vf.IsDir() {
				continue
			}
			version, ok := manifestVersionFromFile(vf.Name())
			if !ok {
				continue
			}
			out = append(out, DatasetIdentity{Name: name, Version: version})
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Name != out[j].Name {
			return out[i].Name < out[j].Name
		}
		return out[i].Version < out[j].Version
	})
	return out, nil
}

func (c *LocalDatasetCatalog) manifestPath(name, version string) (string, error) {
	if err := validateManifestName(name); err != nil {
		return "", fmt.Errorf("%w: invalid dataset name %q: %v", errs.ErrInvalidArgument, name, err)
	}
	if err := validateManifestName(version); err != nil {
		return "", fmt.Errorf("%w: invalid dataset version %q: %v", errs.ErrInvalidArgument, version, err)
	}
	nameDir, err := SafeJoin(c.root, name)
	if err != nil {
		return "", err
	}
	fileName := version + ".manifest.json"
	full, err := SafeJoin(nameDir, fileName)
	if err != nil {
		// version is already validated, but keep guard explicit.
		return "", err
	}
	// SafeJoin hanya leksikal: symlink yang sudah ada di dalam root
	// (mis. <root>/<name> -> /outside) dapat mengarahkan Put/Resolve
	// keluar root. Selesaikan symlink direktori induk dan pastikan
	// hasil resolusinya tetap di dalam root yang terselesaikan.
	resolvedRoot, err := filepath.EvalSymlinks(c.root)
	if err != nil {
		return "", fmt.Errorf("resolve catalog root: %w", err)
	}
	parent := filepath.Dir(full)
	resolvedParent, err := filepath.EvalSymlinks(parent)
	if err != nil {
		if os.IsNotExist(err) {
			return full, nil
		}
		return "", fmt.Errorf("resolve catalog dir: %w", err)
	}
	rel, err := filepath.Rel(resolvedRoot, resolvedParent)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("%w: manifest path %q escapes catalog root", errs.ErrInvalidArgument, full)
	}
	return filepath.Join(resolvedParent, filepath.Base(full)), nil
}

func manifestVersionFromFile(name string) (string, bool) {
	const suffix = ".manifest.json"
	if !strings.HasSuffix(name, suffix) {
		return "", false
	}
	version := strings.TrimSuffix(name, suffix)
	if err := validateManifestName(version); err != nil {
		return "", false
	}
	return version, true
}

// ObjectStoreManifestResolver membaca manifest dari ObjectStore.
// Kunci manifest dibentuk sebagai <prefix>/<name>/<version>.manifest.json
// (prefix opsional). Adapter ini tidak melakukan fetch jaringan; ia hanya
// memakai kontrak ObjectStore yang sudah ada.
type ObjectStoreManifestResolver struct {
	Store    ObjectStore
	Prefix   string
	MaxBytes int64
}

var _ ManifestResolver = (*ObjectStoreManifestResolver)(nil)

// ResolveManifest membaca dan memvalidasi manifest dari object store.
func (r *ObjectStoreManifestResolver) ResolveManifest(ctx context.Context, name, version string) (DatasetManifest, error) {
	if err := checkContext(ctx); err != nil {
		return DatasetManifest{}, err
	}
	if r == nil || isNil(r.Store) {
		return DatasetManifest{}, fmt.Errorf("%w: nil manifest resolver store", errs.ErrInvalidArgument)
	}
	if err := validateManifestName(name); err != nil {
		return DatasetManifest{}, fmt.Errorf("%w: invalid dataset name %q: %v", errs.ErrInvalidArgument, name, err)
	}
	if err := validateManifestName(version); err != nil {
		return DatasetManifest{}, fmt.Errorf("%w: invalid dataset version %q: %v", errs.ErrInvalidArgument, version, err)
	}
	key := version + ".manifest.json"
	key = name + "/" + key
	prefix := strings.Trim(strings.TrimSpace(r.Prefix), "/")
	if prefix != "" {
		if err := ValidateRelativePath(prefix); err != nil {
			return DatasetManifest{}, fmt.Errorf("manifest prefix: %w", err)
		}
		key = prefix + "/" + key
	}
	rc, err := r.Store.Open(ctx, key)
	if err != nil {
		return DatasetManifest{}, err
	}
	if rc == nil {
		return DatasetManifest{}, fmt.Errorf("%w: object store returned nil reader for %q", errs.ErrInvalidState, key)
	}
	defer rc.Close()
	maxBytes := r.MaxBytes
	if maxBytes <= 0 {
		maxBytes = DefaultMaxManifestBytes
	}
	return ReadManifest(rc, maxBytes)
}

// OpenManifestShard membuka shard manifest dari object store setelah
// memvalidasi kunci shard. Ini adalah helper adapter opsional; pemanggil
// tetap bertanggung jawab memverifikasi checksum sesuai trust policy.
func OpenManifestShard(ctx context.Context, store ObjectStore, shard ManifestShardLayout) (io.ReadCloser, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if isNil(store) {
		return nil, fmt.Errorf("%w: nil object store", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(shard.Key) == "" {
		return nil, fmt.Errorf("%w: shard key must not be empty", errs.ErrInvalidArgument)
	}
	if err := ValidateRelativePath(shard.Key); err != nil {
		return nil, fmt.Errorf("shard %q: %w", shard.ID, err)
	}
	return store.Open(ctx, shard.Key)
}
