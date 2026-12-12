package registry

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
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
	// Identitas fetch terikat ke sourceURL per artifact bila diberikan:
	// model key diturunkan dari URL agar Source URL-aware menerima
	// artifact yang benar untuk setiap URL manifest. Field Model hanya
	// dipakai bila sourceURL kosong. Verifikasi digest tetap dilakukan
	// Fetcher terhadap expectedDigest dari manifest.
	ref := hub.ArtifactRef{Provider: d.Provider, Revision: hub.RevisionID(d.Revision)}
	if sourceURL != "" {
		ref.Model = sanitizeModelKey(sourceURL)
	} else {
		ref.Model = d.Model
	}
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
	return n, nil
}

func sanitizeModelKey(s string) string {
	original := s
	s = strings.ReplaceAll(s, "https://", "")
	s = strings.ReplaceAll(s, "http://", "")
	var b strings.Builder
	for _, r := range s {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '.', r == '_', r == '-':
			b.WriteRune(r)
		default:
			b.WriteByte('-')
		}
	}
	cleaned := b.String()
	if cleaned == "" {
		return "artifact"
	}
	// Suffix hash pendek mencegah tabrakan antara URL berbeda yang
	// menjadi identik setelah sanitasi/pemotoangan (mis. hanya berbeda
	// pada query string bertanda tangan).
	if cleaned != original || len(cleaned) > 55 {
		sum := sha256.Sum256([]byte(original))
		suffix := "-" + hex.EncodeToString(sum[:4])
		if len(cleaned) > 55 {
			cleaned = cleaned[:55]
		}
		cleaned += suffix
	}
	return cleaned
}
