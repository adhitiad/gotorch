package interop

import (
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

func validateManifestFixturePath(path string) error {
	if path == "" || len(path) > 255 || strings.HasPrefix(path, ".") || strings.Contains(path, "..") || strings.HasSuffix(path, ".") {
		return fmt.Errorf("%w: invalid manifest fixture path %q", errs.ErrInvalidArgument, path)
	}
	for _, char := range path {
		if (char >= 'a' && char <= 'z') || (char >= 'A' && char <= 'Z') ||
			(char >= '0' && char <= '9') || char == '-' || char == '_' || char == '.' {
			continue
		}
		return fmt.Errorf("%w: invalid manifest fixture path %q", errs.ErrInvalidArgument, path)
	}
	return nil
}

// VerifyManifestFixtures memeriksa bahwa setiap dimensi parity memiliki fixture
// dan bahwa digest berkasnya sesuai dengan manifest. Fixture dibaca terbatas.
func VerifyManifestFixtures(manifest *ModelCompatibilityManifest, dir string, limits ManifestLimits) error {
	if err := manifest.Validate(); err != nil {
		return err
	}
	if err := limits.Validate(); err != nil {
		return err
	}
	if dir == "" {
		return fmt.Errorf("%w: empty manifest fixture directory", errs.ErrInvalidArgument)
	}
	fixtures := make([]ManifestFixture, len(manifest.Fixtures))
	copy(fixtures, manifest.Fixtures)
	sort.Slice(fixtures, func(i, j int) bool {
		if fixtures[i].Dimension != fixtures[j].Dimension {
			return fixtures[i].Dimension < fixtures[j].Dimension
		}
		return fixtures[i].Path < fixtures[j].Path
	})
	covered := make(map[ManifestDimension]bool, len(fixtures))
	for _, fixture := range fixtures {
		covered[fixture.Dimension] = true
	}
	for _, dimension := range manifestDimensions {
		if manifest.Parity.Has(dimension) != covered[dimension] {
			return fmt.Errorf("%w: manifest parity %s does not match its fixtures", errs.ErrInvalidState, dimension)
		}
	}
	for _, fixture := range fixtures {
		if err := verifyManifestFixture(filepath.Join(dir, fixture.Path), fixture, limits); err != nil {
			return err
		}
	}
	return nil
}

func verifyManifestFixture(path string, fixture ManifestFixture, limits ManifestLimits) error {
	file, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("manifest fixture %q: %w", fixture.Path, err)
	}
	defer file.Close()
	data, err := io.ReadAll(io.LimitReader(file, limits.MaxFixtureBytes+1))
	if err != nil {
		return fmt.Errorf("manifest fixture %q: %w", fixture.Path, err)
	}
	if int64(len(data)) > limits.MaxFixtureBytes {
		return &ResourceLimitError{
			Limit: "manifest_fixture_bytes", Actual: int64(len(data)), Allowed: limits.MaxFixtureBytes,
		}
	}
	sum := sha256.Sum256(data)
	actual := hex.EncodeToString(sum[:])
	if subtle.ConstantTimeCompare([]byte(actual), []byte(fixture.Digest)) != 1 {
		return fmt.Errorf("%w: manifest fixture %q digest mismatch", ErrIntegrityMismatch, fixture.Path)
	}
	return nil
}
