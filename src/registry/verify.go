package registry

import (
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/inspect"
	"github.com/adhitiad/gotorch/src/interop"
)

// Kode problem verifikasi bersifat tertutup untuk konsumen machine-readable.
const (
	ProblemArtifactDigestMismatch = "artifact_digest_mismatch"
	ProblemArtifactMissing        = "artifact_missing"
	ProblemPathEscape             = "path_escape"
	ProblemManifestMissing        = "manifest_missing"
	ProblemManifestInvalid        = "manifest_invalid"
)

// ArtifactStatus adalah hasil verifikasi satu artefak.
type ArtifactStatus struct {
	Path     string `json:"path"`
	Verified bool   `json:"verified"`
	Message  string `json:"message,omitempty"`
}

// Report adalah hasil verifikasi satu entri. OK bernilai benar hanya bila semua
// pemeriksaan lolos; problem tidak menggagalkan proses verifikasi itu sendiri.
type Report struct {
	Name     string            `json:"name"`
	OK       bool              `json:"ok"`
	Problems []inspect.Problem `json:"problems"`
	Artifact []ArtifactStatus  `json:"artifacts"`
}

// Verify memeriksa satu model dalam registry. Direktori model dan artefak
// harus berada di bawah direktori berkas registry, termasuk setelah symlink
// diresolusikan bila jalur tersebut ada.
func Verify(reg *Registry, name, registryPath string, limits Limits) (Report, error) {
	if err := limits.Validate(); err != nil {
		return Report{}, err
	}
	if reg == nil {
		return Report{}, fmt.Errorf("%w: nil model registry", errs.ErrInvalidArgument)
	}
	entry, ok := reg.Lookup(name)
	if !ok {
		return Report{}, fmt.Errorf("%w: unknown model %q", errs.ErrUnsupportedOperation, name)
	}
	base, err := registryBase(registryPath)
	if err != nil {
		return Report{}, err
	}
	modelDir, err := containedPath(base, entry.Directory)
	if err != nil {
		return Report{}, err
	}
	report := Report{Name: entry.Name, OK: true, Problems: []inspect.Problem{}, Artifact: []ArtifactStatus{}}
	info, err := inspect.Model(modelDir, limits.Inspect)
	if err != nil {
		return report, fmt.Errorf("inspect model %q: %w", entry.Name, err)
	}
	report.Problems = append(report.Problems, info.Problems...)
	for _, artifact := range entry.Artifacts {
		status := verifyArtifact(modelDir, artifact, limits.Inspect.Manifest.MaxFixtureBytes)
		report.Artifact = append(report.Artifact, status)
		if !status.Verified {
			code := ProblemArtifactDigestMismatch
			if status.Message == "artifact is missing" {
				code = ProblemArtifactMissing
			}
			report.Problems = append(report.Problems, inspect.Problem{Code: code, Message: status.Message})
		}
	}
	if entry.Manifest != "" {
		report.Problems = append(report.Problems, verifyManifest(modelDir, entry.Manifest, limits)...)
	}
	report.OK = len(report.Problems) == 0
	return report, nil
}

// VerifyAll memeriksa semua entri dalam urutan nama terurut. Satu entri rusak
// tidak menghentikan pemeriksaan entri lain.
func VerifyAll(reg *Registry, registryPath string, limits Limits) ([]Report, error) {
	if reg == nil {
		return nil, fmt.Errorf("%w: nil model registry", errs.ErrInvalidArgument)
	}
	reports := make([]Report, 0, len(reg.Entries()))
	for _, entry := range reg.Entries() {
		report, err := Verify(reg, entry.Name, registryPath, limits)
		if err != nil {
			return nil, err
		}
		reports = append(reports, report)
	}
	return reports, nil
}

func registryBase(registryPath string) (string, error) {
	if err := validateFilePath(registryPath); err != nil {
		return "", err
	}
	abs, err := filepath.Abs(filepath.Dir(registryPath))
	if err != nil {
		return "", fmt.Errorf("resolve registry directory: %w", err)
	}
	resolved, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return "", fmt.Errorf("resolve registry directory symlinks: %w", err)
	}
	return resolved, nil
}

// ContainedPath menyelesaikan relative terhadap base yang sudah
// ter-resolve dan menolak hasil yang keluar dari base setelah
// symlink dievaluasi (bila jalur ada). Dipakai jalur CLI yang
// mengingest berkas model ke CAS agar symlink tidak diikuti
// keluar dari direktori model (regresi D5-4).
func ContainedPath(base, relative string) (string, error) {
	return containedPath(base, relative)
}

func containedPath(base, relative string) (string, error) {
	candidate := filepath.Join(base, filepath.FromSlash(relative))
	abs, err := filepath.Abs(candidate)
	if err != nil {
		return "", fmt.Errorf("resolve local path %q: %w", relative, err)
	}
	if resolved, err := filepath.EvalSymlinks(abs); err == nil {
		abs = resolved
	}
	rel, err := filepath.Rel(base, abs)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("%w: path %q escapes the registry directory", errs.ErrInvalidArgument, relative)
	}
	return abs, nil
}

func verifyArtifact(modelDir string, artifact Artifact, maxBytes int64) ArtifactStatus {
	status := ArtifactStatus{Path: artifact.Path, Verified: false}
	path, err := containedPath(modelDir, artifact.Path)
	if err != nil {
		status.Message = err.Error()
		return status
	}
	file, err := os.Open(path)
	if errors.Is(err, os.ErrNotExist) {
		status.Message = "artifact is missing"
		return status
	}
	if err != nil {
		status.Message = err.Error()
		return status
	}
	defer file.Close()
	data, err := io.ReadAll(io.LimitReader(file, maxBytes+1))
	if err != nil {
		status.Message = err.Error()
		return status
	}
	if int64(len(data)) > maxBytes {
		status.Message = "artifact exceeds the fixture byte limit"
		return status
	}
	sum := sha256.Sum256(data)
	actual := hex.EncodeToString(sum[:])
	if subtle.ConstantTimeCompare([]byte(actual), []byte(artifact.Digest)) != 1 {
		status.Message = "artifact digest mismatch"
		return status
	}
	status.Verified = true
	return status
}

func verifyManifest(modelDir, manifest string, limits Limits) []inspect.Problem {
	path, err := containedPath(modelDir, manifest)
	if err != nil {
		return []inspect.Problem{{Code: ProblemPathEscape, Message: err.Error()}}
	}
	file, err := os.Open(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return []inspect.Problem{{Code: ProblemManifestMissing, Message: "declared manifest is missing"}}
		}
		return []inspect.Problem{{Code: ProblemManifestInvalid, Message: err.Error()}}
	}
	data, readErr := io.ReadAll(io.LimitReader(file, limits.Inspect.Manifest.MaxFileBytes+1))
	closeErr := file.Close()
	if readErr != nil {
		return []inspect.Problem{{Code: ProblemManifestInvalid, Message: readErr.Error()}}
	}
	if closeErr != nil {
		return []inspect.Problem{{Code: ProblemManifestInvalid, Message: closeErr.Error()}}
	}
	if int64(len(data)) > limits.Inspect.Manifest.MaxFileBytes {
		return []inspect.Problem{{Code: ProblemManifestInvalid, Message: "declared manifest exceeds the manifest byte limit"}}
	}
	// End-to-end bundle validation when the declared manifest is a GoTorch
	// model bundle manifest or the directory contains one.
	bundleManifestPath := filepath.Join(modelDir, interop.ModelBundleManifestFile)
	if filepath.Base(manifest) == interop.ModelBundleManifestFile || samePath(path, bundleManifestPath) {
		if _, _, err := interop.ReadModelBundlePlan(modelDir); err != nil {
			return []inspect.Problem{{Code: ProblemManifestInvalid, Message: err.Error()}}
		}
		return nil
	}
	if _, err := os.Stat(bundleManifestPath); err == nil {
		if _, _, err := interop.ReadModelBundlePlan(modelDir); err != nil {
			return []inspect.Problem{{Code: ProblemManifestInvalid, Message: err.Error()}}
		}
	}
	return nil
}

func samePath(a, b string) bool {
	cleanA := filepath.Clean(a)
	cleanB := filepath.Clean(b)
	if cleanA == cleanB {
		return true
	}
	realA, errA := filepath.EvalSymlinks(cleanA)
	realB, errB := filepath.EvalSymlinks(cleanB)
	return errA == nil && errB == nil && realA == realB
}
