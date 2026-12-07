package data

import (
	"archive/tar"
	"archive/zip"
	"compress/gzip"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

const (
	// DefaultMaxExtractFiles membatasi jumlah entri arsip yang diekstrak.
	DefaultMaxExtractFiles = 4096
	// DefaultMaxExtractBytes membatasi total byte terdekompresi saat ekstraksi.
	DefaultMaxExtractBytes int64 = 1 << 30 // 1 GiB
	// DefaultMaxExtractEntryBytes membatasi ukuran satu entri arsip.
	DefaultMaxExtractEntryBytes int64 = 256 << 20 // 256 MiB
)

// ExtractLimits membatasi ekstraksi arsip.
type ExtractLimits struct {
	MaxFiles      int
	MaxTotalBytes int64
	MaxEntryBytes int64
}

func (l ExtractLimits) withDefaults() ExtractLimits {
	if l.MaxFiles <= 0 {
		l.MaxFiles = DefaultMaxExtractFiles
	}
	if l.MaxTotalBytes <= 0 {
		l.MaxTotalBytes = DefaultMaxExtractBytes
	}
	if l.MaxEntryBytes <= 0 {
		l.MaxEntryBytes = DefaultMaxExtractEntryBytes
	}
	return l
}

// ValidateRelativePath menolak path kosong, absolut, bervolume, titik dua
// (drive/ADS Windows), backslash, NUL, atau yang mengandung traversal keluar
// dari root. Pemeriksaan titik dua dan backslash dilakukan manual agar
// berperilaku sama di semua OS: filepath.VolumeName hanya mengenali volume
// Windows pada host Windows, sehingga "C:/x" akan lolos di Linux tanpa ini.
func ValidateRelativePath(value string) error {
	if strings.TrimSpace(value) == "" {
		return fmt.Errorf("%w: empty path", errs.ErrInvalidArgument)
	}
	if strings.ContainsRune(value, 0) {
		return fmt.Errorf("%w: path contains NUL", errs.ErrInvalidArgument)
	}
	if strings.Contains(value, "\\") {
		return fmt.Errorf("%w: path %q must use forward slashes", errs.ErrInvalidArgument, value)
	}
	if strings.Contains(value, ":") {
		return fmt.Errorf("%w: path %q must not contain ':' (drive/ADS)", errs.ErrInvalidArgument, value)
	}
	if strings.HasPrefix(value, "/") || path.IsAbs(value) || filepath.IsAbs(value) || filepath.VolumeName(value) != "" {
		return fmt.Errorf("%w: path %q must be relative", errs.ErrInvalidArgument, value)
	}
	cleaned := path.Clean(value)
	if cleaned == "." || cleaned == ".." || strings.HasPrefix(cleaned, "../") {
		return fmt.Errorf("%w: path %q escapes root", errs.ErrInvalidArgument, value)
	}
	return nil
}

// SafeJoin menggabungkan root dengan path relatif yang sudah divalidasi dan
// memastikan hasil akhir tetap di dalam root.
func SafeJoin(root, rel string) (string, error) {
	if strings.TrimSpace(root) == "" {
		return "", fmt.Errorf("%w: empty root", errs.ErrInvalidArgument)
	}
	if err := ValidateRelativePath(rel); err != nil {
		return "", err
	}
	absRoot, err := filepath.Abs(root)
	if err != nil {
		return "", fmt.Errorf("%w: resolve root %q: %v", errs.ErrInvalidArgument, root, err)
	}
	absRoot = filepath.Clean(absRoot)
	full := filepath.Join(absRoot, filepath.FromSlash(path.Clean(rel)))
	relToRoot, err := filepath.Rel(absRoot, full)
	if err != nil || relToRoot == ".." || strings.HasPrefix(relToRoot, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("%w: path %q escapes root", errs.ErrInvalidArgument, rel)
	}
	return full, nil
}

// SafeExtractTarGzip mengekstrak arsip tar.gz ke destDir dengan validasi
// traversal, tipe entri, symlink/hardlink, dan batas ukuran.
func SafeExtractTarGzip(srcPath, destDir string, limits ExtractLimits) error {
	if err := ensureDestDir(destDir); err != nil {
		return err
	}
	f, err := os.Open(srcPath)
	if err != nil {
		return fmt.Errorf("open archive %q: %w", srcPath, err)
	}
	defer f.Close()
	gz, err := gzip.NewReader(io.LimitReader(f, limits.withDefaults().MaxTotalBytes+1))
	if err != nil {
		return fmt.Errorf("%w: open gzip archive: %v", errs.ErrInvalidArgument, err)
	}
	defer gz.Close()
	return safeExtractTar(tar.NewReader(gz), destDir, limits)
}

func safeExtractTar(tr *tar.Reader, destDir string, limits ExtractLimits) error {
	limits = limits.withDefaults()
	var files int
	var total int64
	for {
		hdr, err := tr.Next()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return fmt.Errorf("%w: read tar entry: %v", errs.ErrInvalidArgument, err)
		}
		files++
		if files > limits.MaxFiles {
			return fmt.Errorf("%w: archive file count exceeds limit %d", errs.ErrInvalidArgument, limits.MaxFiles)
		}
		name := strings.TrimPrefix(hdr.Name, "./")
		if name == "" {
			continue
		}
		if err := ValidateRelativePath(name); err != nil {
			return fmt.Errorf("archive entry %q: %w", hdr.Name, err)
		}
		target, err := SafeJoin(destDir, name)
		if err != nil {
			return fmt.Errorf("archive entry %q: %w", hdr.Name, err)
		}
		switch hdr.Typeflag {
		case tar.TypeDir:
			if err := os.MkdirAll(target, 0o750); err != nil {
				return fmt.Errorf("create dir %q: %w", name, err)
			}
		case tar.TypeReg, tar.TypeRegA:
			if hdr.Size < 0 || hdr.Size > limits.MaxEntryBytes {
				return fmt.Errorf("%w: archive entry %q size %d exceeds limit", errs.ErrInvalidArgument, name, hdr.Size)
			}
			if total+hdr.Size > limits.MaxTotalBytes {
				return fmt.Errorf("%w: archive total bytes exceed limit %d", errs.ErrInvalidArgument, limits.MaxTotalBytes)
			}
			if err := os.MkdirAll(filepath.Dir(target), 0o750); err != nil {
				return fmt.Errorf("create parent dir for %q: %w", name, err)
			}
			n, err := writeExtractedFile(target, tr, limits.MaxEntryBytes)
			if err != nil {
				return fmt.Errorf("extract %q: %w", name, err)
			}
			total += n
			if total > limits.MaxTotalBytes {
				return fmt.Errorf("%w: archive total bytes exceed limit %d", errs.ErrInvalidArgument, limits.MaxTotalBytes)
			}
		case tar.TypeSymlink, tar.TypeLink:
			return fmt.Errorf("%w: archive entry %q uses unsupported link type", errs.ErrInvalidArgument, name)
		default:
			return fmt.Errorf("%w: archive entry %q has unsupported type %v", errs.ErrInvalidArgument, name, hdr.Typeflag)
		}
	}
}

// SafeExtractZip mengekstrak arsip zip ke destDir dengan validasi yang sama.
func SafeExtractZip(srcPath, destDir string, limits ExtractLimits) error {
	if err := ensureDestDir(destDir); err != nil {
		return err
	}
	zr, err := zip.OpenReader(srcPath)
	if err != nil {
		return fmt.Errorf("%w: open zip archive: %v", errs.ErrInvalidArgument, err)
	}
	defer zr.Close()
	limits = limits.withDefaults()
	if len(zr.File) > limits.MaxFiles {
		return fmt.Errorf("%w: archive file count exceeds limit %d", errs.ErrInvalidArgument, limits.MaxFiles)
	}
	var total int64
	for _, f := range zr.File {
		name := strings.TrimPrefix(f.Name, "./")
		if name == "" || strings.HasSuffix(f.Name, "/") {
			if name != "" {
				if err := ValidateRelativePath(strings.TrimSuffix(name, "/")); err != nil {
					return fmt.Errorf("archive entry %q: %w", f.Name, err)
				}
				target, err := SafeJoin(destDir, strings.TrimSuffix(name, "/"))
				if err != nil {
					return err
				}
				if err := os.MkdirAll(target, 0o750); err != nil {
					return fmt.Errorf("create dir %q: %w", name, err)
				}
			}
			continue
		}
		if err := ValidateRelativePath(name); err != nil {
			return fmt.Errorf("archive entry %q: %w", f.Name, err)
		}
		target, err := SafeJoin(destDir, name)
		if err != nil {
			return fmt.Errorf("archive entry %q: %w", f.Name, err)
		}
		if f.Mode()&os.ModeSymlink != 0 {
			return fmt.Errorf("%w: archive entry %q uses unsupported symlink", errs.ErrInvalidArgument, name)
		}
		size := int64(f.UncompressedSize64)
		if size < 0 || size > limits.MaxEntryBytes || total+size > limits.MaxTotalBytes {
			return fmt.Errorf("%w: archive entry %q exceeds size limits", errs.ErrInvalidArgument, name)
		}
		rc, err := f.Open()
		if err != nil {
			return fmt.Errorf("open zip entry %q: %w", name, err)
		}
		n, copyErr := writeExtractedFile(target, rc, limits.MaxEntryBytes)
		closeErr := rc.Close()
		if copyErr != nil {
			return fmt.Errorf("extract %q: %w", name, copyErr)
		}
		if closeErr != nil {
			return fmt.Errorf("close zip entry %q: %w", name, closeErr)
		}
		total += n
		if total > limits.MaxTotalBytes {
			return fmt.Errorf("%w: archive total bytes exceed limit %d", errs.ErrInvalidArgument, limits.MaxTotalBytes)
		}
	}
	return nil
}

func ensureDestDir(destDir string) error {
	if strings.TrimSpace(destDir) == "" {
		return fmt.Errorf("%w: empty destination directory", errs.ErrInvalidArgument)
	}
	if err := os.MkdirAll(destDir, 0o750); err != nil {
		return fmt.Errorf("create destination %q: %w", destDir, err)
	}
	return nil
}

func writeExtractedFile(target string, r io.Reader, maxBytes int64) (int64, error) {
	if err := os.MkdirAll(filepath.Dir(target), 0o750); err != nil {
		return 0, err
	}
	f, err := os.OpenFile(target, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return 0, err
	}
	n, copyErr := io.Copy(f, io.LimitReader(r, maxBytes+1))
	syncErr := f.Sync()
	closeErr := f.Close()
	if copyErr != nil {
		_ = os.Remove(target)
		return n, copyErr
	}
	if n > maxBytes {
		_ = os.Remove(target)
		return n, fmt.Errorf("%w: extracted entry exceeds limit %d bytes", errs.ErrInvalidArgument, maxBytes)
	}
	if syncErr != nil {
		_ = os.Remove(target)
		return n, syncErr
	}
	if closeErr != nil {
		_ = os.Remove(target)
		return n, closeErr
	}
	return n, nil
}
