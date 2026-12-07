package hub

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

const (
	cacheArtifactFile = "artifact.bin"
	cachePartialFile  = "artifact.partial"
)

// safeCacheComponent menolak nama komponen cache yang dapat keluar dari
// direktori cache: kosong, ".", "..", mengandung separator atau karakter
// kontrol, atau terlalu panjang.
func safeCacheComponent(label, value string) error {
	if value == "" || value == "." || value == ".." || len(value) > 255 {
		return fmt.Errorf("%w: %s %q is not a safe cache path component", errs.ErrInvalidArgument, label, value)
	}
	if strings.ContainsAny(value, `/\`) {
		return fmt.Errorf("%w: %s %q contains a path separator", errs.ErrInvalidArgument, label, value)
	}
	for _, r := range value {
		if r < 0x20 || r == 0x7f {
			return fmt.Errorf("%w: %s %q contains a control character", errs.ErrInvalidArgument, label, value)
		}
	}
	return nil
}

// cacheRevisionDir membangun dan memverifikasi direktori cache untuk satu
// revisi. Setiap komponen divalidasi dan hasil akhir harus tetap berada di
// bawah root, sehingga metadata provider/model/revisi tidak dapat melakukan
// path traversal.
func cacheRevisionDir(cacheDir string, ref ArtifactRef) (string, error) {
	if strings.TrimSpace(cacheDir) == "" {
		return "", fmt.Errorf("%w: cache directory is required", errs.ErrInvalidArgument)
	}
	for _, component := range []struct {
		label string
		value string
	}{
		{"provider", ref.Provider},
		{"model", ref.Model},
		{"revision", string(ref.Revision)},
	} {
		if err := safeCacheComponent(component.label, component.value); err != nil {
			return "", err
		}
	}
	root, err := filepath.Abs(cacheDir)
	if err != nil {
		return "", err
	}
	dir := filepath.Join(root, "hub", ref.Provider, ref.Model, string(ref.Revision))
	relative, err := filepath.Rel(root, dir)
	if err != nil || relative == ".." || strings.HasPrefix(relative, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("%w: cache path escapes the cache directory", errs.ErrInvalidArgument)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", fmt.Errorf("create hub cache dir: %w", err)
	}
	return dir, nil
}

// enforceCacheBudget menghapus artifact final terlama (berdasarkan waktu
// modifikasi) sampai artifact baru muat dalam anggaran. Hanya berkas yang
// dikenali cache ini (`artifact.bin`) yang dipertimbangkan; isi direktori
// lain tidak pernah disentuh. Cache kosong atau berkas aneh dilewati.
func enforceCacheBudget(cacheDir string, incoming, maxCacheBytes int64) error {
	if maxCacheBytes <= 0 || incoming > maxCacheBytes {
		return fmt.Errorf("%w: artifact %d bytes exceeds cache budget %d", errs.ErrResourceExhausted, incoming, maxCacheBytes)
	}
	root := filepath.Join(cacheDir, "hub")
	type cachedArtifact struct {
		path    string
		size    int64
		modTime int64
	}
	artifacts := make([]cachedArtifact, 0)
	var total int64
	err := filepath.WalkDir(root, func(path string, entry os.DirEntry, walkErr error) error {
		if walkErr != nil {
			if os.IsNotExist(walkErr) {
				return nil
			}
			return walkErr
		}
		if entry.IsDir() || entry.Name() != cacheArtifactFile {
			return nil
		}
		info, err := entry.Info()
		if err != nil {
			return nil
		}
		artifacts = append(artifacts, cachedArtifact{path: path, size: info.Size(), modTime: info.ModTime().UnixNano()})
		total += info.Size()
		return nil
	})
	if err != nil {
		return fmt.Errorf("scan hub cache: %w", err)
	}
	sort.Slice(artifacts, func(i, j int) bool { return artifacts[i].modTime < artifacts[j].modTime })
	for _, artifact := range artifacts {
		if total+incoming <= maxCacheBytes {
			break
		}
		if err := os.Remove(artifact.path); err != nil && !os.IsNotExist(err) {
			return fmt.Errorf("evict hub cache entry: %w", err)
		}
		total -= artifact.size
	}
	if total+incoming > maxCacheBytes {
		return fmt.Errorf("%w: cache cannot fit %d bytes within %d", errs.ErrResourceExhausted, incoming, maxCacheBytes)
	}
	return nil
}
