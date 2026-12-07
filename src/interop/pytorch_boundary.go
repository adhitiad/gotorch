package interop

import (
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// PyTorchBoundaryContractVersion adalah versi kontrak batas API dan runtime
// Python. Perubahan klasifikasi, status, atau jalur migrasi harus menaikkan
// versi ini dan direview sebagai perubahan kompatibilitas.
const PyTorchBoundaryContractVersion uint32 = 1

// PyTorchCompatibilityKind membedakan tiga hal yang sering tertukar dalam
// klaim kompatibilitas PyTorch: migrasi artefak, terjemahan API, dan
// pengikatan runtime. Ketiganya tidak boleh saling menyiratkan.
type PyTorchCompatibilityKind string

const (
	// PyTorchKindArtifactMigration berarti artefak dapat dihasilkan di luar
	// core dan divalidasi sebagai data oleh parser GoTorch yang terikat.
	PyTorchKindArtifactMigration PyTorchCompatibilityKind = "artifact_migration"
	// PyTorchKindAPITranslation berarti konsep PyTorch ditulis ulang dengan
	// API GoTorch yang setara secara fungsional terbatas. Ini bukan
	// kompatibilitas source-level.
	PyTorchKindAPITranslation PyTorchCompatibilityKind = "api_translation"
	// PyTorchKindRuntimeBinding berarti pengikatan ke runtime Python atau
	// PyTorch. Core GoTorch tidak mengadopsinya.
	PyTorchKindRuntimeBinding PyTorchCompatibilityKind = "runtime_binding"
)

// String mengembalikan nama kanonik jenis kompatibilitas.
func (k PyTorchCompatibilityKind) String() string { return string(k) }

// Validate memeriksa apakah jenis kompatibilitas dikenal.
func (k PyTorchCompatibilityKind) Validate() error {
	switch k {
	case PyTorchKindArtifactMigration, PyTorchKindAPITranslation, PyTorchKindRuntimeBinding:
		return nil
	default:
		return fmt.Errorf("%w: unknown PyTorch compatibility kind %q", errs.ErrInvalidArgument, k)
	}
}

// PyTorchCompatibilityBoundary adalah satu baris matriks batas. Status
// menggambarkan kematangan jalur GoTorch yang dinyatakan, sedangkan
// SourceCompatible dan CoreBinding selalu memisahkan janji yang secara
// eksplisit tidak dibuat oleh GoTorch.
type PyTorchCompatibilityBoundary struct {
	Concept           string                   `json:"concept"`
	Kind              PyTorchCompatibilityKind `json:"kind"`
	GoTorchEquivalent string                   `json:"gotorch_equivalent"`
	Status            SupportStatus            `json:"status"`
	SourceCompatible  bool                     `json:"source_compatible"`
	CoreBinding       bool                     `json:"core_binding"`
	Notes             string                   `json:"notes"`
}

// Validate memeriksa satu baris batas kompatibilitas.
func (b PyTorchCompatibilityBoundary) Validate() error {
	if strings.TrimSpace(b.Concept) == "" || b.Concept != strings.TrimSpace(b.Concept) {
		return fmt.Errorf("%w: PyTorch compatibility concept is required", errs.ErrInvalidArgument)
	}
	if err := b.Kind.Validate(); err != nil {
		return err
	}
	if strings.TrimSpace(b.GoTorchEquivalent) == "" {
		return fmt.Errorf("%w: %s GoTorch equivalent is required", errs.ErrInvalidArgument, b.Concept)
	}
	if err := b.Status.Validate(); err != nil {
		return fmt.Errorf("%s status: %w", b.Concept, err)
	}
	if strings.TrimSpace(b.Notes) == "" {
		return fmt.Errorf("%w: %s boundary notes are required", errs.ErrInvalidArgument, b.Concept)
	}
	return nil
}

// pytorchCompatibilityBoundaries adalah daftar tertutup batas yang dijanjikan
// dan yang secara eksplisit tidak dijanjikan. Baris API hanya berarti contoh
// terjemahan manual tersedia; tidak satu pun berarti kode PyTorch dapat
// dikompilasi atau dijalankan tanpa perubahan sebagai kode GoTorch.
var pytorchCompatibilityBoundaries = []PyTorchCompatibilityBoundary{
	{
		Concept: "safetensors_weights", Kind: PyTorchKindArtifactMigration,
		GoTorchEquivalent: "interop.SafetensorsFile and LoadSafetensorsWeights",
		Status:            StatusExperimental, SourceCompatible: false, CoreBinding: false,
		Notes: "Artefak Safetensors yang terikat dapat dimuat; ini adalah migrasi data, bukan kompatibilitas API torch.Tensor.",
	},
	{
		Concept: "onnx_subset", Kind: PyTorchKindArtifactMigration,
		GoTorchEquivalent: "interop.ONNXModel with the declared operator matrix",
		Status:            StatusExperimental, SourceCompatible: false, CoreBinding: false,
		Notes: "Hanya operator, dtype, IR, dan opset dalam matriks ONNX yang diterima.",
	},
	{
		Concept: "optimizer_scheduler_state", Kind: PyTorchKindArtifactMigration,
		GoTorchEquivalent: "interop.NewSGDFromPyTorchState, NewAdamFromPyTorchState, and NewSchedulerFromPyTorchState",
		Status:            StatusExperimental, SourceCompatible: false, CoreBinding: false,
		Notes: "Hanya representasi state hasil sanitasi subset T11.5 yang diterima; pickle optimizer ditolak di core.",
	},
	{
		Concept: "pickle_checkpoints", Kind: PyTorchKindArtifactMigration,
		GoTorchEquivalent: "none; rejected by core conversion plans",
		Status:            StatusUnsupported, SourceCompatible: false, CoreBinding: false,
		Notes: ".pt/.pth/.bin/.pkl/.pickle/.ckpt tidak pernah dideerialisasi oleh core; gunakan jalur konversi T11.4.",
	},
	{
		Concept: "torch.Tensor", Kind: PyTorchKindAPITranslation,
		GoTorchEquivalent: "tensor.Tensor values, plus autograd.Variable for differentiable leaves",
		Status:            StatusExperimental, SourceCompatible: false, CoreBinding: false,
		Notes: "Nilai tensor GoTorch memiliki kepemilikan, salinan eksplisit, dan tanpa promosi tipe implisit; bukan drop-in torch.Tensor.",
	},
	{
		Concept: "torch.nn.Module", Kind: PyTorchKindAPITranslation,
		GoTorchEquivalent: "nn.Module composition with ModuleBase, layers, Parameters, and StateDict",
		Status:            StatusExperimental, SourceCompatible: false, CoreBinding: false,
		Notes: "Modul ditulis ulang dengan komposisi GoTorch dan konteks eksplisit; tidak ada kompatibilitas source-level atau warisan API Python.",
	},
	{
		Concept: "torch.autograd", Kind: PyTorchKindAPITranslation,
		GoTorchEquivalent: "autograd.Tape with nn.Context variables and explicit Backward",
		Status:            StatusExperimental, SourceCompatible: false, CoreBinding: false,
		Notes: "Graf direkam pada Tape yang diberikan pemanggil; tidak ada autograd engine global atau paritas API torch.autograd.",
	},
	{
		Concept: "torch.compile", Kind: PyTorchKindAPITranslation,
		GoTorchEquivalent: "compiler.Graph and explicit compiler Session APIs",
		Status:            StatusUnsupported, SourceCompatible: false, CoreBinding: false,
		Notes: "Tidak ada dekorator, graph capture, atau paritas source-level torch.compile; graf harus dibangun dan divalidasi secara eksplisit.",
	},
	{
		Concept: "torch.distributed", Kind: PyTorchKindAPITranslation,
		GoTorchEquivalent: "src/distributed Go-native run, rank, membership, and collective contracts",
		Status:            StatusUnsupported, SourceCompatible: false, CoreBinding: false,
		Notes: "Tidak ada paritas API torch.distributed; aplikasi mengadopsi kontrak GoTorch secara eksplisit.",
	},
	{
		Concept: "python_runtime_binding", Kind: PyTorchKindRuntimeBinding,
		GoTorchEquivalent: "none in core",
		Status:            StatusUnsupported, SourceCompatible: false, CoreBinding: false,
		Notes: "Embedding interpreter Python, LibTorch, dan binding runtime Python tidak diadopsi ke core; build dan runtime model tetap Go-native.",
	},
	{
		Concept: "external_converter_process", Kind: PyTorchKindRuntimeBinding,
		GoTorchEquivalent: "PyTorchConversionPlan plus ValidateConvertedPyTorchArtifact",
		Status:            StatusExperimental, SourceCompatible: false, CoreBinding: false,
		Notes: "Proses converter terpisah yang terpercaya boleh menghasilkan artefak; core tidak memanggilnya dan hanya memvalidasi keluarannya. Kegagalannya terisolasi dari runtime GoTorch.",
	},
}

// PyTorchCompatibilityBoundaries mengembalikan salinan matriks batas aktif.
func PyTorchCompatibilityBoundaries() []PyTorchCompatibilityBoundary {
	result := make([]PyTorchCompatibilityBoundary, len(pytorchCompatibilityBoundaries))
	copy(result, pytorchCompatibilityBoundaries)
	return result
}

// LookupPyTorchCompatibilityBoundary mencari satu baris berdasarkan konsep.
func LookupPyTorchCompatibilityBoundary(concept string) (PyTorchCompatibilityBoundary, bool) {
	for _, entry := range pytorchCompatibilityBoundaries {
		if entry.Concept == concept {
			return entry, true
		}
	}
	return PyTorchCompatibilityBoundary{}, false
}

// ValidatePyTorchCompatibilityBoundaries memeriksa konsistensi matriks batas,
// termasuk janji eksplisit bahwa API bernama tidak kompatibel secara
// source-level dan tidak ada baris yang menjadi core Python binding.
func ValidatePyTorchCompatibilityBoundaries() error {
	if len(pytorchCompatibilityBoundaries) == 0 {
		return fmt.Errorf("%w: PyTorch compatibility boundary matrix is empty", errs.ErrInvalidState)
	}
	seen := make(map[string]struct{}, len(pytorchCompatibilityBoundaries))
	for i, entry := range pytorchCompatibilityBoundaries {
		if err := entry.Validate(); err != nil {
			return fmt.Errorf("entry %d: %w", i, err)
		}
		if _, duplicate := seen[entry.Concept]; duplicate {
			return fmt.Errorf("%w: duplicate PyTorch compatibility concept %q", errs.ErrInvalidArgument, entry.Concept)
		}
		seen[entry.Concept] = struct{}{}
		if entry.CoreBinding {
			return fmt.Errorf("%w: PyTorch compatibility concept %q must not be a core runtime binding", errs.ErrInvalidState, entry.Concept)
		}
	}
	for _, concept := range []string{"torch.Tensor", "torch.nn.Module", "torch.autograd", "torch.compile", "torch.distributed"} {
		entry, ok := LookupPyTorchCompatibilityBoundary(concept)
		if !ok {
			return fmt.Errorf("%w: missing PyTorch compatibility boundary for %q", errs.ErrInvalidState, concept)
		}
		if entry.Kind != PyTorchKindAPITranslation || entry.SourceCompatible {
			return fmt.Errorf("%w: %q must be documented as non-source-compatible API translation", errs.ErrInvalidState, concept)
		}
	}
	return nil
}
