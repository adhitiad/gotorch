package rag

import (
	"context"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

// LoadedDocument adalah satu file yang dimuat loader beserta teksnya.
type LoadedDocument struct {
	Path      string // path relatif terhadap root, pemisah slash
	Text      string
	MediaType MediaType
}

// LoaderLimits membatasi pemuatan direktori: jumlah file, byte per file,
// dan total byte. Nilai nol berarti default konservatif.
type LoaderLimits struct {
	MaxFiles        int
	MaxFileBytes    int64
	MaxTotalBytes   int64
	IncludeMarkdown bool // hanya bermakna bila diisi eksplisit lewat DefaultLoaderLimits; nol struct memakai default
}

// DefaultLoaderLimits mengembalikan batas loader direktori yang konservatif.
func DefaultLoaderLimits() LoaderLimits {
	return LoaderLimits{
		MaxFiles:        1000,
		MaxFileBytes:    4 << 20,
		MaxTotalBytes:   64 << 20,
		IncludeMarkdown: true,
	}
}

func (l LoaderLimits) withDefaults() LoaderLimits {
	if l.MaxFiles == 0 && l.MaxFileBytes == 0 && l.MaxTotalBytes == 0 && !l.IncludeMarkdown {
		return DefaultLoaderLimits()
	}
	if l.MaxFiles <= 0 {
		l.MaxFiles = 1000
	}
	if l.MaxFileBytes <= 0 {
		l.MaxFileBytes = 4 << 20
	}
	if l.MaxTotalBytes <= 0 {
		l.MaxTotalBytes = 64 << 20
	}
	return l
}

func (l LoaderLimits) Validate() error {
	if l.MaxFiles < 0 || l.MaxFileBytes < 0 || l.MaxTotalBytes < 0 {
		return fmt.Errorf("%w: loader limits must be non-negative", errs.ErrInvalidArgument)
	}
	return nil
}

// LoadTextReader membaca teks terbatas dari reader dan memvalidasi UTF-8.
// maxBytes <= 0 memakai default 4 MiB.
func LoadTextReader(ctx context.Context, reader io.Reader, maxBytes int64) (string, error) {
	if ctx == nil {
		return "", errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if reader == nil {
		return "", fmt.Errorf("%w: loader reader is nil", errs.ErrInvalidArgument)
	}
	if maxBytes <= 0 {
		maxBytes = 4 << 20
	}
	raw, err := io.ReadAll(io.LimitReader(reader, maxBytes+1))
	if err != nil {
		return "", fmt.Errorf("read loader input: %w", err)
	}
	if int64(len(raw)) > maxBytes {
		return "", fmt.Errorf("%w: loader input exceeds %d bytes", errs.ErrResourceExhausted, maxBytes)
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if !utf8.Valid(raw) {
		return "", fmt.Errorf("%w: loader input is not valid UTF-8", errs.ErrInvalidSerialization)
	}
	return string(raw), nil
}

// LoadDirectory memuat semua file .txt/.md (dan .markdown) di bawah root
// secara rekursif dan deterministik (urut path relatif). Symlink dan file
// di luar root yang ter-resolve ditolak; batas jumlah file, byte per file,
// dan total byte ditegakkan sebelum isi dibaca penuh.
func LoadDirectory(ctx context.Context, root string, limits LoaderLimits) ([]LoadedDocument, error) {
	if ctx == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := limits.Validate(); err != nil {
		return nil, err
	}
	limits = limits.withDefaults()
	absRoot, err := filepath.Abs(root)
	if err != nil {
		return nil, fmt.Errorf("resolve loader root: %w", err)
	}
	realRoot, err := filepath.EvalSymlinks(absRoot)
	if err != nil {
		return nil, fmt.Errorf("%w: loader root: %v", errs.ErrInvalidArgument, err)
	}

	var documents []LoadedDocument
	var totalBytes int64
	walkErr := filepath.WalkDir(realRoot, func(path string, entry fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		rel, relErr := filepath.Rel(realRoot, path)
		if relErr != nil {
			return relErr
		}
		if entry.Type()&fs.ModeSymlink != 0 {
			// Symlink (file atau direktori) tidak diikuti: jalur keluar
			// root tidak pernah terbuka berdasar nama tautan.
			if path == realRoot {
				return nil
			}
			return fmt.Errorf("%w: loader refuses symlink %q", errs.ErrInvalidArgument, filepath.ToSlash(rel))
		}
		if entry.IsDir() {
			return nil
		}
		mediaType, ok := loaderMediaType(entry.Name(), limits.IncludeMarkdown)
		if !ok {
			return nil
		}
		info, err := entry.Info()
		if err != nil {
			return err
		}
		if info.Size() > limits.MaxFileBytes {
			return fmt.Errorf("%w: loader file %q %d bytes exceeds limit %d", errs.ErrResourceExhausted, filepath.ToSlash(rel), info.Size(), limits.MaxFileBytes)
		}
		if len(documents) >= limits.MaxFiles {
			return fmt.Errorf("%w: loader file count exceeds %d", errs.ErrResourceExhausted, limits.MaxFiles)
		}
		totalBytes += info.Size()
		if totalBytes > limits.MaxTotalBytes {
			return fmt.Errorf("%w: loader total bytes exceeds %d", errs.ErrResourceExhausted, limits.MaxTotalBytes)
		}
		file, err := os.Open(path)
		if err != nil {
			return err
		}
		text, readErr := LoadTextReader(ctx, file, limits.MaxFileBytes)
		_ = file.Close()
		if readErr != nil {
			return fmt.Errorf("load %q: %w", filepath.ToSlash(rel), readErr)
		}
		documents = append(documents, LoadedDocument{
			Path:      filepath.ToSlash(rel),
			Text:      text,
			MediaType: mediaType,
		})
		return nil
	})
	if walkErr != nil {
		return nil, walkErr
	}
	sort.Slice(documents, func(i, j int) bool { return documents[i].Path < documents[j].Path })
	if documents == nil {
		documents = []LoadedDocument{}
	}
	return documents, nil
}

func loaderMediaType(name string, includeMarkdown bool) (MediaType, bool) {
	lower := strings.ToLower(name)
	switch {
	case strings.HasSuffix(lower, ".txt"):
		return MediaTextPlain, true
	case includeMarkdown && (strings.HasSuffix(lower, ".md") || strings.HasSuffix(lower, ".markdown")):
		return MediaMarkdown, true
	default:
		return "", false
	}
}
