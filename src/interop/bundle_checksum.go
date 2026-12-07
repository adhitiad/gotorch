package interop

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// FileChecksum mengembalikan digest sha256:<hex> untuk berkas path.
func FileChecksum(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return "sha256:" + hex.EncodeToString(h.Sum(nil)), nil
}

func verifyBundleChecksums(dir string, checksums map[string]string) error {
	if len(checksums) == 0 {
		return nil
	}
	names := make([]string, 0, len(checksums))
	for name := range checksums {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		want := checksums[name]
		if want == "" {
			continue
		}
		if err := validateShardFileName(name); err != nil {
			return err
		}
		got, err := FileChecksum(filepath.Join(dir, name))
		if err != nil {
			return fmt.Errorf("verify bundle checksum %s: %w", name, err)
		}
		if got != want {
			return fmt.Errorf("%w: checksum mismatch for %q", errs.ErrInvalidState, name)
		}
	}
	return nil
}
