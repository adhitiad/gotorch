// Package inference menyediakan runtime model untuk artefak terkuantisasi
// (GGUF dan ONNX terbatas) dalam TASK_14. File ini mengimplementasikan
// T14.7 (compatibility, security and parity evidence): manifest
// kompatibilitas terkuantisasi yang ditandatangani untuk setiap kombinasi
// model/kuantisasi yang didukung.
//
// Klaim per format, arsitektur, tipe kuantisasi, dan platform dilaporkan
// terpisah per level kompatibilitas (artifact-readable,
// architecture-mappable, executable, parity-verified,
// training-compatible). Level yang lebih tinggi mensyaratkan level di
// bawahnya. ParityVerified hanya diklaim bila ada bukti golden yang
// dibandingkan terhadap referensi independen dengan toleransi terpin.
package inference

import (
	"encoding/json"
	"fmt"
	"runtime"
	"sort"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/interop"
)

// QuantizedCompatibilityManifestVersion adalah versi skema manifest
// kompatibilitas terkuantisasi.
const QuantizedCompatibilityManifestVersion = 1

// CompatibilityLevels mencatat lima level kompatibilitas secara terpisah.
// Level yang lebih rendah tidak pernah mengimplikasikan level yang lebih
// tinggi.
type CompatibilityLevels struct {
	ArtifactReadable     bool `json:"artifact_readable"`
	ArchitectureMappable bool `json:"architecture_mappable"`
	Executable           bool `json:"executable"`
	ParityVerified       bool `json:"parity_verified"`
	TrainingCompatible   bool `json:"training_compatible"`
}

// QuantizedCompatibilityEntry adalah satu klaim dukungan terkuantisasi.
type QuantizedCompatibilityEntry struct {
	Format       string              `json:"format"`
	Architecture string              `json:"architecture"`
	QuantType    string              `json:"quant_type"`
	ComputeDType string              `json:"compute_dtype"`
	ContextLimit int64               `json:"context_limit,omitempty"`
	Levels       CompatibilityLevels `json:"levels"`
	Evidence     []string            `json:"evidence,omitempty"`
	Reference    string              `json:"reference,omitempty"`
	Notes        string              `json:"notes,omitempty"`
}

func (e QuantizedCompatibilityEntry) key() string {
	return e.Format + "\x00" + e.Architecture + "\x00" + e.QuantType + "\x00" + e.ComputeDType
}

// Validate memeriksa satu entri: urutan level konsisten dan klaim parity
// wajib memiliki evidence serta referensi terpin.
func (e QuantizedCompatibilityEntry) Validate() error {
	if strings.TrimSpace(e.Format) == "" || strings.TrimSpace(e.Architecture) == "" ||
		strings.TrimSpace(e.QuantType) == "" || strings.TrimSpace(e.ComputeDType) == "" {
		return fmt.Errorf("%w: compatibility entry requires format, architecture, quant type and compute dtype", errs.ErrInvalidArgument)
	}
	if e.Levels.ParityVerified && !e.Levels.Executable {
		return fmt.Errorf("%w: entry %s parity-verified requires executable", errs.ErrInvalidArgument, e.key())
	}
	if e.Levels.Executable && !e.Levels.ArchitectureMappable {
		return fmt.Errorf("%w: entry %s executable requires architecture-mappable", errs.ErrInvalidArgument, e.key())
	}
	if e.Levels.ArchitectureMappable && !e.Levels.ArtifactReadable {
		return fmt.Errorf("%w: entry %s architecture-mappable requires artifact-readable", errs.ErrInvalidArgument, e.key())
	}
	if e.Levels.TrainingCompatible && !e.Levels.ParityVerified {
		return fmt.Errorf("%w: entry %s training-compatible requires parity-verified", errs.ErrInvalidArgument, e.key())
	}
	if e.Levels.ParityVerified {
		if len(e.Evidence) == 0 {
			return fmt.Errorf("%w: entry %s parity-verified requires evidence", errs.ErrInvalidArgument, e.key())
		}
		if strings.TrimSpace(e.Reference) == "" {
			return fmt.Errorf("%w: entry %s parity-verified requires a pinned reference", errs.ErrInvalidArgument, e.key())
		}
	}
	for _, ev := range e.Evidence {
		if strings.TrimSpace(ev) == "" {
			return fmt.Errorf("%w: entry %s has empty evidence", errs.ErrInvalidArgument, e.key())
		}
	}
	return nil
}

// QuantizedCompatibilityManifest adalah manifest kompatibilitas
// terkuantisasi yang ditandatangani untuk satu platform bukti.
type QuantizedCompatibilityManifest struct {
	SchemaVersion int                           `json:"schema_version"`
	Platform      string                        `json:"platform"`
	Entries       []QuantizedCompatibilityEntry `json:"entries"`
	Unsupported   []string                      `json:"unsupported,omitempty"`
}

// Validate memeriksa manifest secara keseluruhan.
func (m QuantizedCompatibilityManifest) Validate() error {
	if m.SchemaVersion != QuantizedCompatibilityManifestVersion {
		return fmt.Errorf("%w: quantized compatibility manifest schema version %d, want %d", errs.ErrUnsupportedSerializationVersion, m.SchemaVersion, QuantizedCompatibilityManifestVersion)
	}
	if !strings.Contains(m.Platform, "/") {
		return fmt.Errorf("%w: quantized compatibility manifest platform %q must be GOOS/GOARCH", errs.ErrInvalidArgument, m.Platform)
	}
	if len(m.Entries) == 0 {
		return fmt.Errorf("%w: quantized compatibility manifest has no entries", errs.ErrInvalidArgument)
	}
	seen := make(map[string]struct{}, len(m.Entries))
	for i := range m.Entries {
		entry := m.Entries[i]
		if err := entry.Validate(); err != nil {
			return fmt.Errorf("entry %d: %w", i, err)
		}
		key := entry.key()
		if _, dup := seen[key]; dup {
			return fmt.Errorf("%w: duplicate quantized compatibility entry %q", errs.ErrInvalidArgument, key)
		}
		seen[key] = struct{}{}
	}
	return nil
}

// sortedCopy mengembalikan salinan manifest dengan entri terurut untuk
// serialisasi deterministik.
func (m QuantizedCompatibilityManifest) sortedCopy() QuantizedCompatibilityManifest {
	cp := m
	cp.Entries = append([]QuantizedCompatibilityEntry(nil), m.Entries...)
	for i := range cp.Entries {
		cp.Entries[i].Evidence = append([]string(nil), m.Entries[i].Evidence...)
	}
	sort.Slice(cp.Entries, func(i, j int) bool {
		return cp.Entries[i].key() < cp.Entries[j].key()
	})
	return cp
}

// MarshalJSON mengserialisasi manifest secara deterministik (entri terurut).
func (m QuantizedCompatibilityManifest) MarshalJSON() ([]byte, error) {
	type manifestAlias QuantizedCompatibilityManifest
	return json.Marshal(manifestAlias(m.sortedCopy()))
}

// BuildQuantizedCompatibilityManifest membangun manifest dari registry
// aktual runtime: arsitektur GGUF yang didukung, tipe GGML yang dapat
// didekode, dan subset QDQ/QOperator ONNX yang dapat dieksekusi. Platform
// kosong berarti platform runtime saat ini (GOOS/GOARCH).
func BuildQuantizedCompatibilityManifest(platform string) (QuantizedCompatibilityManifest, error) {
	if platform == "" {
		platform = runtime.GOOS + "/" + runtime.GOARCH
	}
	if !strings.Contains(platform, "/") {
		return QuantizedCompatibilityManifest{}, fmt.Errorf("%w: platform %q must be GOOS/GOARCH", errs.ErrInvalidArgument, platform)
	}

	manifest := QuantizedCompatibilityManifest{
		SchemaVersion: QuantizedCompatibilityManifestVersion,
		Platform:      platform,
	}

	// Entri GGUF per arsitektur dan tipe yang dapat didekode. Parity
	// terhadap framework eksternal tidak diklaim: evidence yang ada adalah
	// golden sintetis self-consistency.
	ggufEvidence := []string{"TestGGUFLoadAndForward", "TestGGUFLoadRejectsMissingTensor", "TestGGUFGeneratorForwardUsesFullHistory", "TestGGUFIncrementalMatchesFullRecomputeGreedy", "TestGGUFIncrementalManualForwardMatchesFullHistory", "TestGGUFIncrementalPrefixSeedReconstruction", "TestQ6KGoldenDyadicBlocks", "TestGGUFLoadQ6KReferenceForward", "TestGGMLBF16GoldenDecode", "TestGGUFLoadBF16ReferenceForward"}
	for _, arch := range SupportedGGUFArchitectures() {
		for _, ggmlType := range interop.GGMLTypes() {
			manifest.Entries = append(manifest.Entries, QuantizedCompatibilityEntry{
				Format:       "gguf",
				Architecture: arch,
				QuantType:    ggmlType.String(),
				ComputeDType: "float32",
				Levels: CompatibilityLevels{
					ArtifactReadable:     true,
					ArchitectureMappable: true,
					Executable:           true,
					ParityVerified:       false,
					TrainingCompatible:   false,
				},
				Evidence:  ggufEvidence,
				Reference: "synthetic-golden self-consistency only; no external-framework parity claimed",
				Notes:     "weights dequantize to the compute dtype at load; generation is incremental KV-state (T30.1)",
			})
		}
	}

	// Entri ONNX per jalur terkuantisasi yang dapat dieksekusi. Parity
	// diverifikasi terhadap formula referensi independen di harness tes.
	onnxReference := "independent Pure Go reference formulas (ONNX spec equations); tolerance pinned in onnx_parity_test.go"
	onnxEntries := []QuantizedCompatibilityEntry{
		{
			Format: "onnx-qdq", Architecture: "graph-subset", QuantType: "int8", ComputeDType: "float32",
			Levels:    CompatibilityLevels{ArtifactReadable: true, ArchitectureMappable: true, Executable: true, ParityVerified: true, TrainingCompatible: false},
			Evidence:  []string{"TestONNXExecutorQuantizeLinear", "TestONNXExecutorDequantizeLinear", "TestONNXExecutorQDQRoundTrip"},
			Reference: onnxReference,
			Notes:     "QuantizeLinear/DequantizeLinear QDQ pair",
		},
		{
			Format: "onnx-qdq", Architecture: "graph-subset", QuantType: "uint8", ComputeDType: "float32",
			Levels:    CompatibilityLevels{ArtifactReadable: true, ArchitectureMappable: true, Executable: true, ParityVerified: true, TrainingCompatible: false},
			Evidence:  []string{"TestQOpParityVsFloatReference"},
			Reference: onnxReference,
			Notes:     "QuantizeLinear/DequantizeLinear QDQ pair (uint8 zero-point path)",
		},
		{
			Format: "onnx-qoperator", Architecture: "graph-subset", QuantType: "int8-matmul-integer", ComputeDType: "float32",
			Levels:    CompatibilityLevels{ArtifactReadable: true, ArchitectureMappable: true, Executable: true, ParityVerified: true, TrainingCompatible: false},
			Evidence:  []string{"TestONNXExecutorMatMulInteger", "TestQOpParityVsFloatReference"},
			Reference: onnxReference,
			Notes:     "MatMulInteger rank-2 int8 with optional scalar zero-points",
		},
		{
			Format: "onnx-qoperator", Architecture: "graph-subset", QuantType: "uint8-dynamic-quantize", ComputeDType: "float32",
			Levels:    CompatibilityLevels{ArtifactReadable: true, ArchitectureMappable: true, Executable: true, ParityVerified: true, TrainingCompatible: false},
			Evidence:  []string{"TestONNXExecutorDynamicQuantizeLinear", "TestQOpParityVsFloatReference"},
			Reference: onnxReference,
			Notes:     "DynamicQuantizeLinear per-tensor uint8",
		},
		{
			Format: "onnx-qoperator", Architecture: "graph-subset", QuantType: "int8-qlinear-add", ComputeDType: "float32",
			Levels:    CompatibilityLevels{ArtifactReadable: true, ArchitectureMappable: true, Executable: true, ParityVerified: true, TrainingCompatible: false},
			Evidence:  []string{"TestONNXExecutorQLinearAdd", "TestQOpParityVsFloatReference"},
			Reference: onnxReference,
			Notes:     "QLinearAdd requantized addition",
		},
		{
			Format: "onnx-qoperator", Architecture: "graph-subset", QuantType: "uint8-qlinear-add", ComputeDType: "float32",
			Levels:    CompatibilityLevels{ArtifactReadable: true, ArchitectureMappable: true, Executable: true, ParityVerified: true, TrainingCompatible: false},
			Evidence:  []string{"TestQOpParityVsFloatReference"},
			Reference: onnxReference,
			Notes:     "QLinearAdd requantized addition (uint8 output path)",
		},
	}
	manifest.Entries = append(manifest.Entries, onnxEntries...)

	manifest.Unsupported = []string{
		"gguf Q2_K/Q3_K/Q4_K/Q5_K/Q8_K: size-registered only, no decoder in the executable subset",
		"gguf IQ-family tensor types: not registered",
		"onnx int4/uint4 quantization (including int4 DynamicQuantizeLinear/MatMulInteger variants): not supported",
		"onnx QLinearConv/QLinearMatMul/QLinearGlobalAveragePool and other QOperators outside the closed registry: rejected",
		"training-compatible: inference runtime only; optimizer-state migration for quantized checkpoints is not claimed",
		"platforms other than the manifest platform: require their own evidence run",
	}

	manifest = manifest.sortedCopy()
	if err := manifest.Validate(); err != nil {
		return QuantizedCompatibilityManifest{}, err
	}
	return manifest, nil
}
