package registry

import (
	"context"
	"fmt"
	"io"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// ImportPolicy membatasi import artefak model.
type ImportPolicy struct {
	MaxFiles       int
	MaxFileBytes   int64
	MaxTotalBytes  int64
	AllowedOrigins []string // skema/host asal yang diizinkan, mis. "https://huggingface.co"
}

func (p ImportPolicy) withDefaults() ImportPolicy {
	if p.MaxFiles <= 0 {
		p.MaxFiles = MaxTensorFiles
	}
	if p.MaxFileBytes <= 0 {
		p.MaxFileBytes = MaxCASBlobBytes
	}
	if p.MaxTotalBytes <= 0 {
		p.MaxTotalBytes = MaxCASBlobBytes
	}
	return p
}

func (p ImportPolicy) Validate() error {
	p = p.withDefaults()
	if p.MaxFiles <= 0 || p.MaxFiles > MaxTensorFiles {
		return fmt.Errorf("%w: invalid max files", errs.ErrInvalidArgument)
	}
	if p.MaxFileBytes <= 0 || p.MaxTotalBytes <= 0 || p.MaxFileBytes > p.MaxTotalBytes {
		return fmt.Errorf("%w: invalid import byte limits", errs.ErrInvalidArgument)
	}
	for _, o := range p.AllowedOrigins {
		if err := validateOriginAllowlistEntry(o); err != nil {
			return err
		}
	}
	return nil
}

func validateOriginAllowlistEntry(origin string) error {
	origin = strings.TrimSpace(origin)
	if origin == "" || len(origin) > MaxSourceURLBytes {
		return fmt.Errorf("%w: invalid allowlist origin", errs.ErrInvalidArgument)
	}
	u, err := url.Parse(origin)
	if err != nil || u.Scheme == "" || u.Host == "" {
		return fmt.Errorf("%w: allowlist origin must be absolute URL with host", errs.ErrInvalidArgument)
	}
	switch strings.ToLower(u.Scheme) {
	case "https", "http", "file":
	default:
		return fmt.Errorf("%w: allowlist origin scheme is not allowed", errs.ErrInvalidArgument)
	}
	return nil
}

// EnforceOriginAllowlist menolak origin remote yang tidak ada di allowlist.
// Jika allowlist kosong, origin remote ditolak (fail-closed).
func EnforceOriginAllowlist(origin string, allowed []string) error {
	if err := validateOriginAllowlistEntry(origin); err != nil {
		return err
	}
	if len(allowed) == 0 {
		return fmt.Errorf("%w: remote origin is not allowlisted", errs.ErrInvalidArgument)
	}
	u, err := url.Parse(origin)
	if err != nil {
		return fmt.Errorf("%w: invalid origin", errs.ErrInvalidArgument)
	}
	for _, a := range allowed {
		au, err := url.Parse(strings.TrimSpace(a))
		if err != nil {
			continue
		}
		if strings.EqualFold(au.Scheme, u.Scheme) && strings.EqualFold(au.Host, u.Host) && hasPathPrefix(u.Path, au.Path) {
			return nil
		}
	}
	return fmt.Errorf("%w: origin %q is not allowlisted", errs.ErrInvalidArgument, u.Scheme+"://"+u.Host)
}

func hasPathPrefix(path, prefix string) bool {
	if prefix == "" || prefix == "/" {
		return true
	}
	if !strings.HasPrefix(prefix, "/") {
		prefix = "/" + prefix
	}
	if !strings.HasPrefix(path, "/") {
		path = "/" + path
	}
	return path == prefix || strings.HasPrefix(path, strings.TrimSuffix(prefix, "/")+"/")
}

// ImportLocalManifestResult adalah hasil import lokal.
type ImportLocalManifestResult struct {
	Entry      Entry
	Manifest   ModelManifest
	Files      int
	TotalBytes int64
}

// ImportLocalManifest mengimpor artefak model dari direktori sumber lokal ke
// provider lokal secara bertahap: salin ke staging, verifikasi digest, pindah ke
// lokasi final, lalu publish metadata registry. Kegagalan sebelum publish tidak
// mengekspos model sebagai siap.
func (p *LocalProvider) ImportLocalManifest(ctx context.Context, srcDir string, m *ModelManifest, policy ImportPolicy) (ImportLocalManifestResult, error) {
	var res ImportLocalManifestResult
	if err := checkContext(ctx); err != nil {
		return res, err
	}
	if p == nil {
		return res, fmt.Errorf("%w: nil local provider", errs.ErrInvalidArgument)
	}
	if m == nil {
		return res, fmt.Errorf("%w: nil model manifest", errs.ErrInvalidArgument)
	}
	if err := m.Validate(); err != nil {
		return res, err
	}
	if err := policy.Validate(); err != nil {
		return res, err
	}
	policy = policy.withDefaults()
	if m.Source.URL != "" {
		u, err := url.Parse(m.Source.URL)
		if err == nil && u.Scheme != "" && u.Host != "" && strings.ToLower(u.Scheme) != "file" {
			if err := EnforceOriginAllowlist(m.Source.URL, policy.AllowedOrigins); err != nil {
				return res, err
			}
		}
	}
	if len(m.Artifacts) > policy.MaxFiles {
		return res, fmt.Errorf("%w: import file count %d exceeds limit %d", errs.ErrInvalidArgument, len(m.Artifacts), policy.MaxFiles)
	}
	if strings.TrimSpace(srcDir) == "" {
		return res, fmt.Errorf("%w: invalid source directory", errs.ErrInvalidArgument)
	}
	srcAbs, err := filepath.Abs(srcDir)
	if err != nil {
		return res, fmt.Errorf("resolve source dir: %w", err)
	}
	srcRoot, err := filepath.EvalSymlinks(srcAbs)
	if err != nil {
		return res, fmt.Errorf("resolve source dir symlinks: %w", err)
	}

	// reject duplicate revision/name early
	p.mu.Lock()
	if _, exists := p.reg.Lookup(m.Model.Name); exists {
		p.mu.Unlock()
		return res, fmt.Errorf("%w: duplicate model %q", errs.ErrInvalidArgument, m.Model.Name)
	}
	for _, e := range p.reg.Entries() {
		if e.Revision != "" && e.Revision == m.Revision {
			p.mu.Unlock()
			return res, fmt.Errorf("%w: duplicate revision %q", errs.ErrInvalidArgument, m.Revision)
		}
	}
	p.mu.Unlock()

	finalRel := filepath.ToSlash(filepath.Join("models", m.Model.Name, m.Revision))
	finalAbs := filepath.Join(p.root, filepath.FromSlash(finalRel))
	if err := ensureNoEscape(p.root, finalAbs); err != nil {
		return res, err
	}
	if _, err := os.Stat(finalAbs); err == nil {
		return res, fmt.Errorf("%w: import destination already exists", errs.ErrInvalidArgument)
	} else if !os.IsNotExist(err) {
		return res, fmt.Errorf("stat import destination: %w", err)
	}

	stageRoot := filepath.Join(p.root, ".staging")
	if err := os.MkdirAll(stageRoot, 0o755); err != nil {
		return res, fmt.Errorf("create staging root: %w", err)
	}
	stageAbs, err := os.MkdirTemp(stageRoot, "import-*")
	if err != nil {
		return res, fmt.Errorf("create staging dir: %w", err)
	}
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.RemoveAll(stageAbs)
		}
	}()

	var total int64
	paths := make([]string, 0, len(m.Artifacts))
	for _, art := range m.Artifacts {
		if err := checkContext(ctx); err != nil {
			return res, err
		}
		srcPath, err := containedPath(srcRoot, art.Path)
		if err != nil {
			return res, err
		}
		dstPath, err := containedPath(stageAbs, art.Path)
		if err != nil {
			return res, err
		}
		n, err := copyFileBounded(srcPath, dstPath, policy.MaxFileBytes)
		if err != nil {
			return res, fmt.Errorf("stage artifact %q: %w", art.Name, err)
		}
		if art.Size > 0 && n != art.Size {
			return res, fmt.Errorf("%w: artifact %q size mismatch: got %d want %d", errs.ErrInvalidArgument, art.Name, n, art.Size)
		}
		total += n
		if total > policy.MaxTotalBytes {
			return res, fmt.Errorf("%w: import total bytes exceed limit %d", errs.ErrInvalidArgument, policy.MaxTotalBytes)
		}
		paths = append(paths, art.Path)
	}
	// verify staged digests before publish
	if err := VerifyManifestArtifactDigests(ctx, m, policy.MaxFileBytes, func(rel string) (string, error) {
		return containedPath(stageAbs, rel)
	}); err != nil {
		return res, err
	}
	if err := writeModelManifestFile(stageAbs, m); err != nil {
		return res, err
	}

	// publish: move staged dir to final (atomic within filesystem when destination absent)
	if err := os.MkdirAll(filepath.Dir(finalAbs), 0o755); err != nil {
		return res, fmt.Errorf("create model dir: %w", err)
	}
	// Tandai finalRel sebagai pending-import sebelum rename terlihat:
	// GC yang berjalan tepat sesudah rename tetapi sebelum Publish
	// akan melihat penanda ini dan mempertahankan direktori.
	p.markPendingImport(finalRel)
	defer p.clearPendingImport(finalRel)
	if err := os.Rename(stageAbs, finalAbs); err != nil {
		return res, fmt.Errorf("publish staged import: %w", err)
	}
	cleanup = false

	// build registry entry
	entry := Entry{
		Name:         m.Model.Name,
		Version:      "0.0.0",
		Directory:    finalRel,
		Description:  "Imported model " + m.Model.Name,
		Artifacts:    make([]Artifact, 0, len(m.Artifacts)),
		Revision:     m.Revision,
		License:      m.License,
		Architecture: m.Architecture.Name,
		Tokenizer:    m.Tokenizer.Type,
		Manifest:     ModelManifestFileName,
		Metadata:     map[string]string{"source": m.Source.URL, "publisher": m.Source.Publisher},
	}
	if entry.Metadata["source"] == "" {
		delete(entry.Metadata, "source")
	}
	if entry.Metadata["publisher"] == "" {
		delete(entry.Metadata, "publisher")
	}
	if len(entry.Metadata) == 0 {
		entry.Metadata = nil
	}
	if len(m.DTypes) > 0 {
		entry.DType = m.DTypes[0]
	}
	sort.Strings(paths)
	for _, art := range m.Artifacts {
		d := strings.TrimPrefix(art.Digest, "sha256:")
		entry.Artifacts = append(entry.Artifacts, Artifact{Path: art.Path, Digest: d})
	}
	// keep deterministic order by path
	sort.Slice(entry.Artifacts, func(i, j int) bool { return entry.Artifacts[i].Path < entry.Artifacts[j].Path })

	if err := p.Publish(ctx, entry); err != nil {
		_ = os.RemoveAll(finalAbs)
		return res, err
	}
	res = ImportLocalManifestResult{Entry: entry, Manifest: m.Clone(), Files: len(m.Artifacts), TotalBytes: total}
	return res, nil
}

// writeModelManifestFile menulis manifest model sebagai registry-manifest.json
// di direktori staging agar provenance, digest, dan field interchange
// bertahan melalui publikasi. Nama berkas yang bertabrakan dengan artefak
// produser, dan manifest yang melebihi batas baca ParseModelManifest,
// ditolak sebelum publish.
func writeModelManifestFile(stageAbs string, m *ModelManifest) error {
	for _, art := range m.Artifacts {
		if filepath.Clean(art.Path) == ModelManifestFileName {
			return fmt.Errorf("%w: artifact path %q collides with the registry manifest file", errs.ErrInvalidArgument, art.Path)
		}
	}
	data, err := MarshalModelManifest(m)
	if err != nil {
		return fmt.Errorf("marshal model manifest: %w", err)
	}
	if int64(len(data)) > MaxManifestFileBytes {
		return fmt.Errorf("%w: marshaled model manifest exceeds %d bytes", errs.ErrResourceExhausted, MaxManifestFileBytes)
	}
	dst, err := containedPath(stageAbs, ModelManifestFileName)
	if err != nil {
		return err
	}
	return os.WriteFile(dst, data, 0o644)
}

func ensureNoEscape(root, abs string) error {
	rel, err := filepath.Rel(root, abs)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(os.PathSeparator)) {
		return fmt.Errorf("%w: path escapes root", errs.ErrInvalidArgument)
	}
	return nil
}

func copyFileBounded(src, dst string, maxBytes int64) (int64, error) {
	in, err := os.Open(src)
	if err != nil {
		return 0, err
	}
	defer in.Close()
	st, err := in.Stat()
	if err != nil {
		return 0, err
	}
	if !st.Mode().IsRegular() {
		return 0, fmt.Errorf("%w: source is not a regular file", errs.ErrInvalidArgument)
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return 0, err
	}
	out, err := os.OpenFile(dst, os.O_CREATE|os.O_WRONLY|os.O_EXCL, 0o644)
	if err != nil {
		return 0, err
	}
	tmpName := out.Name()
	ok := false
	defer func() {
		_ = out.Close()
		if !ok {
			_ = os.Remove(tmpName)
		}
	}()
	n, err := io.Copy(out, io.LimitReader(in, maxBytes+1))
	if err != nil {
		return 0, err
	}
	if n > maxBytes {
		return 0, fmt.Errorf("%w: file exceeds max bytes %d", errs.ErrInvalidArgument, maxBytes)
	}
	if err := out.Sync(); err != nil {
		return 0, err
	}
	if err := out.Close(); err != nil {
		return 0, err
	}
	ok = true
	return n, nil
}
