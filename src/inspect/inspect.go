// Package inspect menyediakan snapshot diagnostics lingkungan dan inspeksi
// artefak model lokal. Paket ini hanya membaca metadata dan tidak membangun
// modul, memuat bobot penuh atau menjalankan inferensi.
package inspect

import (
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
)

// Kode problem bersifat tertutup dan stabil untuk konsumen machine-readable.
const (
	ProblemUnsupportedPlatform     = "unsupported_platform"
	ProblemCPUFeaturesUnavailable  = "cpu_features_unavailable"
	ProblemInvalidMatrix           = "invalid_compatibility_matrix"
	ProblemMemoryUnavailable       = "memory_unavailable"
	ProblemDeviceDetection         = "device_detection_failed"
	ProblemMissingConfig           = "missing_config"
	ProblemPlannedArchitecture     = "planned_architecture"
	ProblemUnsupportedArchitecture = "unsupported_architecture"
	ProblemMissingManifest         = "missing_manifest"
	ProblemManifestFixture         = "manifest_fixture_mismatch"
	ProblemMissingWeights          = "missing_weights"
	ProblemUnsupportedOperation    = "unsupported_operation"
	ProblemUnsupportedDType        = "unsupported_dtype"
	ProblemUnsupportedLayout       = "unsupported_layout"
	ProblemUnsupportedBackend      = "unsupported_backend"
)

// SingleSafetensorsFileName adalah berkas bobot tunggal yang dikenali inspeksi.
const SingleSafetensorsFileName = "model.safetensors"

// Limits mengumpulkan batas parser interop yang dipakai inspeksi.
type Limits struct {
	HuggingFace interop.HuggingFaceLimits      `json:"huggingface"`
	Manifest    interop.ManifestLimits         `json:"manifest"`
	Index       interop.SafetensorsIndexLimits `json:"index"`
}

// DefaultLimits mengembalikan batas konservatif dari masing-masing parser.
func DefaultLimits() Limits {
	return Limits{
		HuggingFace: interop.DefaultHuggingFaceLimits(),
		Manifest:    interop.DefaultManifestLimits(),
		Index:       interop.DefaultSafetensorsIndexLimits(),
	}
}

// Validate memeriksa ketiga himpunan batas.
func (l Limits) Validate() error {
	if err := l.HuggingFace.Validate(); err != nil {
		return fmt.Errorf("huggingface limits: %w", err)
	}
	if err := l.Manifest.Validate(); err != nil {
		return fmt.Errorf("manifest limits: %w", err)
	}
	if err := l.Index.Validate(); err != nil {
		return fmt.Errorf("index limits: %w", err)
	}
	return nil
}

// Problem adalah temuan diagnostik yang tidak membatalkan snapshot.
type Problem struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

func sortProblems(problems []Problem) {
	sort.Slice(problems, func(i, j int) bool {
		if problems[i].Code != problems[j].Code {
			return problems[i].Code < problems[j].Code
		}
		return problems[i].Message < problems[j].Message
	})
}

func newProblem(code, message string) Problem {
	if message == "" {
		message = code
	}
	return Problem{Code: code, Message: message}
}

func validateDirectory(dir string) error {
	if dir == "" {
		return fmt.Errorf("%w: empty inspection directory", errs.ErrInvalidArgument)
	}
	return nil
}
