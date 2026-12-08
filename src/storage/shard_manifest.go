package storage

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// Shard mendeskripsikan satu shard model yang wajib divalidasi sebelum dibuka.
type Shard struct {
	Name   string
	Size   int64
	SHA256 string // opsional; hex lowercase/uppercase, kosong berarti tidak dicek
}

// ShardManifest adalah daftar shard terurut untuk satu model split.
type ShardManifest struct {
	Shards []Shard
}

// Validate memeriksa nama, ukuran, urutan dasar, dan checksum opsional.
// Path file di-resolve relatif ke baseDir dan harus tetap berada di dalam
// baseDir, termasuk setelah resolusi symlink. Validasi ini adalah pemeriksaan
// saat open-time; pergantian file setelah validasi (TOCTOU) berada di luar
// jaminan ini.
func (m ShardManifest) Validate(baseDir string) ([]string, error) {
	if strings.TrimSpace(baseDir) == "" {
		return nil, fmt.Errorf("%w: shard base dir is required", errs.ErrInvalidArgument)
	}
	if len(m.Shards) == 0 {
		return nil, fmt.Errorf("%w: shard manifest must not be empty", errs.ErrInvalidArgument)
	}
	baseAbs, err := filepath.Abs(baseDir)
	if err != nil {
		return nil, fmt.Errorf("%w: shard base dir: %v", errs.ErrInvalidArgument, err)
	}
	realBase, err := filepath.EvalSymlinks(baseAbs)
	if err != nil {
		return nil, fmt.Errorf("%w: shard base dir: %v", errs.ErrInvalidArgument, err)
	}
	seen := make(map[string]struct{}, len(m.Shards))
	paths := make([]string, 0, len(m.Shards))
	for i, shard := range m.Shards {
		name := shard.Name
		if strings.TrimSpace(name) == "" || filepath.IsAbs(name) {
			return nil, fmt.Errorf("%w: shard[%d] name invalid", errs.ErrInvalidArgument, i)
		}
		clean := filepath.Clean(name)
		if clean == "." || clean == ".." || strings.HasPrefix(clean, ".."+string(filepath.Separator)) {
			return nil, fmt.Errorf("%w: shard[%d] path escapes base dir", errs.ErrInvalidArgument, i)
		}
		full := filepath.Join(baseAbs, clean)
		rel, err := filepath.Rel(baseAbs, full)
		if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			return nil, fmt.Errorf("%w: shard[%d] path escapes base dir", errs.ErrInvalidArgument, i)
		}
		if _, ok := seen[clean]; ok {
			return nil, fmt.Errorf("%w: duplicate shard name %q", errs.ErrInvalidArgument, clean)
		}
		seen[clean] = struct{}{}
		if shard.Size < 0 {
			return nil, fmt.Errorf("%w: shard[%d] size must be non-negative", errs.ErrInvalidArgument, i)
		}
		info, err := os.Stat(full)
		if err != nil {
			return nil, fmt.Errorf("%w: shard[%d] stat: %v", errs.ErrInvalidArgument, i, err)
		}
		if info.IsDir() {
			return nil, fmt.Errorf("%w: shard[%d] is a directory", errs.ErrInvalidArgument, i)
		}
		// Symlink yang menunjuk keluar baseDir harus ditolak: pemeriksaan
		// leksikal di atas tidak cukup untuk path hasil resolusi symlink.
		realFull, err := filepath.EvalSymlinks(full)
		if err != nil {
			return nil, fmt.Errorf("%w: shard[%d] resolve: %v", errs.ErrInvalidArgument, i, err)
		}
		relReal, err := filepath.Rel(realBase, realFull)
		if err != nil || relReal == ".." || strings.HasPrefix(relReal, ".."+string(filepath.Separator)) {
			return nil, fmt.Errorf("%w: shard[%d] path escapes base dir", errs.ErrInvalidArgument, i)
		}
		full = realFull
		if info.Size() != shard.Size {
			return nil, fmt.Errorf("%w: shard[%d] size mismatch: got %d want %d", errs.ErrInvalidArgument, i, info.Size(), shard.Size)
		}
		if shard.SHA256 != "" {
			sum, err := fileSHA256(full)
			if err != nil {
				return nil, fmt.Errorf("%w: shard[%d] checksum: %v", errs.ErrInvalidState, i, err)
			}
			want := strings.ToLower(shard.SHA256)
			if sum != want {
				return nil, fmt.Errorf("%w: shard[%d] sha256 mismatch", errs.ErrInvalidArgument, i)
			}
		}
		paths = append(paths, full)
	}
	return paths, nil
}

func fileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
