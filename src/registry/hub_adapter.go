package registry

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/adhitiad/gotorch/src/hub"
)

// HubBlobDownloader mengadaptasi hub.Fetcher menjadi BlobDownloader.
// Ini menghubungkan flow import manifest multi-artifact dengan unduhan resumable hub.
type HubBlobDownloader struct {
	Fetcher  *hub.Fetcher
	CacheDir string
	Provider string
	Model    string
	Revision string
}

func (d *HubBlobDownloader) Download(ctx context.Context, sourceURL string, expectedDigest string, maxBytes int64, dst string) (int64, error) {
	if d == nil || d.Fetcher == nil {
		return 0, fmt.Errorf("nil hub blob downloader")
	}
	// hub.Fetcher bekerja berbasis ArtifactRef/Source; untuk URL langsung kita gunakan
	// jalur unduhan cache file dengan source URL sebagai model key stabil.
	ref := hub.ArtifactRef{Provider: d.Provider, Model: d.Model, Revision: hub.RevisionID(d.Revision)}
	if ref.Provider == "" {
		ref.Provider = "remote"
	}
	if ref.Model == "" {
		ref.Model = sanitizeModelKey(sourceURL)
	}
	if ref.Revision == "" {
		ref.Revision = hub.RevisionID("rev")
	}
	// Jika source bukan hub.Source URL-aware, caller harus memberi Fetcher.Source yang sesuai.
	// Kita tetap lakukan copy dari cache hasil Fetch ke dst.
	req := hub.FetchRequest{Ref: ref, MaxBytes: maxBytes, CacheDir: d.CacheDir}
	// expectedDigest format sha256:<hex>
	if strings.HasPrefix(expectedDigest, "sha256:") {
		req.ExpectedChecksum = hub.Checksum(strings.TrimPrefix(expectedDigest, "sha256:"))
	} else {
		req.ExpectedChecksum = hub.Checksum(expectedDigest)
	}
	res, err := d.Fetcher.Fetch(ctx, req)
	if err != nil {
		return 0, err
	}
	// copy verified cached file to dst
	in, err := os.Open(res.Path)
	if err != nil {
		return 0, err
	}
	defer in.Close()
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return 0, err
	}
	out, err := os.OpenFile(dst, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return 0, err
	}
	n, copyErr := io.Copy(out, in)
	closeErr := out.Close()
	if copyErr != nil {
		_ = os.Remove(dst)
		return 0, copyErr
	}
	if closeErr != nil {
		_ = os.Remove(dst)
		return 0, closeErr
	}
	_ = sourceURL
	return n, nil
}

func sanitizeModelKey(s string) string {
	s = strings.ReplaceAll(s, "https://", "")
	s = strings.ReplaceAll(s, "http://", "")
	s = strings.ReplaceAll(s, "/", "-")
	s = strings.ReplaceAll(s, ":", "-")
	if len(s) > 64 {
		s = s[:64]
	}
	if s == "" {
		return "artifact"
	}
	return s
}
