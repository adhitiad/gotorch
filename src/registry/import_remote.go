package registry

import (
	"context"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// BlobDownloader mengunduh satu blob remote ke path tujuan lokal.
// Implementasi harus memverifikasi digest/batas dan boleh melanjutkan (resumable).
type BlobDownloader interface {
	Download(ctx context.Context, sourceURL string, expectedDigest string, maxBytes int64, dst string) (int64, error)
}

// ImportRemoteManifest mengimpor artefak manifest dari sumber remote ke provider
// lokal: unduh ke staging (resumable oleh downloader), verifikasi digest, lalu
// publish atomik. sourceByArtifact memetakan nama artefak atau path ke URL sumber.
func (p *LocalProvider) ImportRemoteManifest(ctx context.Context, sourceByArtifact map[string]string, m *ModelManifest, dl BlobDownloader, policy ImportPolicy) (ImportLocalManifestResult, error) {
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
	if dl == nil {
		return res, fmt.Errorf("%w: nil blob downloader", errs.ErrInvalidArgument)
	}
	if err := m.Validate(); err != nil {
		return res, err
	}
	if err := policy.Validate(); err != nil {
		return res, err
	}
	policy = policy.withDefaults()
	if len(m.Artifacts) > policy.MaxFiles {
		return res, fmt.Errorf("%w: import file count %d exceeds limit %d", errs.ErrInvalidArgument, len(m.Artifacts), policy.MaxFiles)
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
	for _, art := range m.Artifacts {
		if err := checkContext(ctx); err != nil {
			return res, err
		}
		srcURL := sourceByArtifact[art.Name]
		if srcURL == "" {
			srcURL = sourceByArtifact[art.Path]
		}
		if strings.TrimSpace(srcURL) == "" {
			return res, fmt.Errorf("%w: missing source URL for artifact %q", errs.ErrInvalidArgument, art.Name)
		}
		u, err := url.Parse(srcURL)
		if err != nil || u.Scheme == "" || u.Host == "" {
			return res, fmt.Errorf("%w: invalid source URL for artifact %q", errs.ErrInvalidArgument, art.Name)
		}
		if strings.ToLower(u.Scheme) != "file" {
			if err := EnforceOriginAllowlist(srcURL, policy.AllowedOrigins); err != nil {
				return res, err
			}
		}
		dstPath, err := containedPath(stageAbs, art.Path)
		if err != nil {
			return res, err
		}
		if err := os.MkdirAll(filepath.Dir(dstPath), 0o755); err != nil {
			return res, err
		}
		n, err := dl.Download(ctx, srcURL, art.Digest, policy.MaxFileBytes, dstPath)
		if err != nil {
			return res, fmt.Errorf("download artifact %q: %w", art.Name, err)
		}
		if art.Size > 0 && n != art.Size {
			return res, fmt.Errorf("%w: artifact %q size mismatch: got %d want %d", errs.ErrInvalidArgument, art.Name, n, art.Size)
		}
		total += n
		if total > policy.MaxTotalBytes {
			return res, fmt.Errorf("%w: import total bytes exceed limit %d", errs.ErrInvalidArgument, policy.MaxTotalBytes)
		}
	}
	// verify staged digests before publish
	if err := VerifyManifestArtifactDigests(ctx, m, policy.MaxFileBytes, func(rel string) (string, error) { return containedPath(stageAbs, rel) }); err != nil {
		return res, err
	}
	if err := writeModelManifestFile(stageAbs, m); err != nil {
		return res, err
	}

	if err := os.MkdirAll(filepath.Dir(finalAbs), 0o755); err != nil {
		return res, fmt.Errorf("create model dir: %w", err)
	}
	// Sama seperti import lokal: tandai pending sebelum rename terlihat
	// agar GC konkuren mempertahankan direktori sampai Publish selesai.
	p.markPendingImport(finalRel)
	defer p.clearPendingImport(finalRel)
	if err := os.Rename(stageAbs, finalAbs); err != nil {
		return res, fmt.Errorf("publish staged import: %w", err)
	}
	cleanup = false

	entry := Entry{Name: m.Model.Name, Version: "0.0.0", Directory: finalRel, Description: "Imported model " + m.Model.Name, Revision: m.Revision, License: m.License, Architecture: m.Architecture.Name, Tokenizer: m.Tokenizer.Type, Manifest: ModelManifestFileName}
	if len(m.DTypes) > 0 {
		entry.DType = m.DTypes[0]
	}
	meta := map[string]string{}
	if m.Source.URL != "" {
		meta["source"] = m.Source.URL
	}
	if m.Source.Publisher != "" {
		meta["publisher"] = m.Source.Publisher
	}
	if len(meta) > 0 {
		entry.Metadata = meta
	}
	for _, art := range m.Artifacts {
		entry.Artifacts = append(entry.Artifacts, Artifact{Path: art.Path, Digest: strings.TrimPrefix(art.Digest, "sha256:")})
	}
	sort.Slice(entry.Artifacts, func(i, j int) bool { return entry.Artifacts[i].Path < entry.Artifacts[j].Path })
	if err := p.Publish(ctx, entry); err != nil {
		_ = os.RemoveAll(finalAbs)
		return res, err
	}
	res = ImportLocalManifestResult{Entry: entry, Manifest: m.Clone(), Files: len(m.Artifacts), TotalBytes: total}
	return res, nil
}

type FuncBlobDownloader func(ctx context.Context, sourceURL string, expectedDigest string, maxBytes int64, dst string) (int64, error)

func (f FuncBlobDownloader) Download(ctx context.Context, sourceURL string, expectedDigest string, maxBytes int64, dst string) (int64, error) {
	return f(ctx, sourceURL, expectedDigest, maxBytes, dst)
}
