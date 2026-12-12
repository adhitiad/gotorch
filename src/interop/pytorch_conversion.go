package interop

import (
	"errors"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
)

// PyTorchConversionContractVersion adalah versi kontrak strategi konversi
// checkpoint PyTorch. Perubahan pada jalur konversi, field rencana, atau
// aturan validasi artefak harus menaikkan versi ini.
const PyTorchConversionContractVersion uint32 = 1

// PyTorchConversionPath mengidentifikasi jalur konversi yang diizinkan.
// Jalur ini adalah metadata proses konversi; peta ini tidak menjalankan kode
// Python dan tidak pernah membuka payload pickle di core GoTorch.
type PyTorchConversionPath string

const (
	// PyTorchConversionStateDictSafetensors berarti state dict diekspor
	// sebagai Safetensors dan artefak keluaran divalidasi oleh GoTorch.
	PyTorchConversionStateDictSafetensors PyTorchConversionPath = "state_dict_safetensors"
	// PyTorchConversionSupportedONNX berarti komputasi diekspor sebagai
	// subset ONNX yang didukung dan artefak keluaran divalidasi oleh GoTorch.
	PyTorchConversionSupportedONNX PyTorchConversionPath = "supported_onnx"
	// PyTorchConversionAuditedExternalConverter berarti utilitas terpisah
	// yang teraudit menghasilkan artefak native GoTorch yang terikat.
	// Sumbernya hanya boleh ditangani di luar core oleh proses converter yang
	// terpercaya; GoTorch tidak membukanya.
	PyTorchConversionAuditedExternalConverter PyTorchConversionPath = "audited_external_converter"
)

// String mengembalikan nama kanonik jalur konversi.
func (p PyTorchConversionPath) String() string { return string(p) }

// Validate memeriksa apakah jalur konversi dikenal.
func (p PyTorchConversionPath) Validate() error {
	switch p {
	case PyTorchConversionStateDictSafetensors, PyTorchConversionSupportedONNX,
		PyTorchConversionAuditedExternalConverter:
		return nil
	default:
		return fmt.Errorf("%w: unknown PyTorch conversion path %q", errs.ErrInvalidArgument, p)
	}
}

// PyTorchConverterRuntime mengidentifikasi lingkungan eksekusi converter.
// Runtime apa pun tetap berada di luar runtime model GoTorch.
type PyTorchConverterRuntime string

const (
	PyTorchConverterRuntimeUnspecified    PyTorchConverterRuntime = ""
	PyTorchConverterRuntimeGoNative       PyTorchConverterRuntime = "go_native"
	PyTorchConverterRuntimePythonExternal PyTorchConverterRuntime = "python_external"
	PyTorchConverterRuntimeOtherExternal  PyTorchConverterRuntime = "other_external"
)

// String mengembalikan nama kanonik runtime converter.
func (r PyTorchConverterRuntime) String() string { return string(r) }

// Validate memeriksa runtime converter yang dinyatakan.
func (r PyTorchConverterRuntime) Validate() error {
	switch r {
	case PyTorchConverterRuntimeGoNative, PyTorchConverterRuntimePythonExternal,
		PyTorchConverterRuntimeOtherExternal:
		return nil
	default:
		return fmt.Errorf("%w: unknown PyTorch converter runtime %q", errs.ErrInvalidArgument, r)
	}
}

// PyTorchConversionPlan mendeskripsikan satu konversi yang diusulkan dan
// prasyarat kepercayaan serta versi untuk converter eksternal apa pun.
// Rencana ini hanya metadata: memvalidasinya tidak menjalankan converter
// dan tidak membuka SourceArtifact. Artefak hasil konversi harus dipilih
// melalui OutputArtifact dan divalidasi ulang oleh GoTorch sebelum dipakai.
type PyTorchConversionPlan struct {
	Pathway                      PyTorchConversionPath   `json:"pathway"`
	SourceArtifact               string                  `json:"source_artifact"`
	OutputArtifact               string                  `json:"output_artifact"`
	ConverterName                string                  `json:"converter_name,omitempty"`
	ConverterVersion             string                  `json:"converter_version,omitempty"`
	PyTorchVersion               string                  `json:"pytorch_version,omitempty"`
	ConverterRuntime             PyTorchConverterRuntime `json:"converter_runtime,omitempty"`
	TrustedExecutionAcknowledged bool                    `json:"trusted_execution_acknowledged,omitempty"`
	RequiresPythonAtRuntime      bool                    `json:"requires_python_at_runtime,omitempty"`
}

// Validate memeriksa rencana konversi. Rencana pickle langsung selalu
// ditolak; payload pickle hanya boleh muncul sebagai masukan proses
// converter eksternal terpercaya yang terpisah dari core.
// TrustedExecutionAcknowledged adalah pernyataan operator bahwa converter
// dijalankan di lingkungan yang dipercaya; pengakuan itu bukan sandbox OS
// dan tidak membatasi akses proses converter.
func (p PyTorchConversionPlan) Validate() error {
	if err := p.Pathway.Validate(); err != nil {
		return err
	}
	source := strings.TrimSpace(p.SourceArtifact)
	output := strings.TrimSpace(p.OutputArtifact)
	if source == "" || output == "" {
		return fmt.Errorf("%w: PyTorch conversion source and output artifacts are required", errs.ErrInvalidArgument)
	}
	if strings.EqualFold(source, output) {
		return fmt.Errorf("%w: PyTorch conversion source and output artifacts must differ", errs.ErrInvalidArgument)
	}
	if p.RequiresPythonAtRuntime {
		return fmt.Errorf("%w: Python must not be a GoTorch model runtime dependency", errs.ErrUnsupportedOperation)
	}
	if p.ConverterRuntime != PyTorchConverterRuntimeUnspecified {
		if err := p.ConverterRuntime.Validate(); err != nil {
			return err
		}
		if err := validatePinnedExternalConverter(p); err != nil {
			return err
		}
	}

	switch p.Pathway {
	case PyTorchConversionStateDictSafetensors:
		if err := CheckWeightSourceSupported(source); err != nil {
			return err
		}
		if err := CheckWeightSourceSupported(output); err != nil {
			return err
		}
	case PyTorchConversionSupportedONNX:
		if !hasPathExtension(source, ".onnx") {
			return fmt.Errorf("%w: ONNX conversion source %q is not a supported ONNX artifact", errs.ErrUnsupportedOperation, source)
		}
		if !hasPathExtension(output, ".onnx") {
			return fmt.Errorf("%w: ONNX conversion output %q must use .onnx", errs.ErrUnsupportedOperation, output)
		}
	case PyTorchConversionAuditedExternalConverter:
		if p.ConverterRuntime == PyTorchConverterRuntimeUnspecified {
			return fmt.Errorf("%w: audited external converter runtime is required", errs.ErrInvalidArgument)
		}
		if err := validatePinnedExternalConverter(p); err != nil {
			return err
		}
		if err := CheckWeightSourceSupported(output); err != nil {
			return err
		}
	}
	return nil
}

func validatePinnedExternalConverter(plan PyTorchConversionPlan) error {
	if !plan.TrustedExecutionAcknowledged {
		return fmt.Errorf("%w: external PyTorch converter requires trusted execution acknowledgement (operator trust, not an OS sandbox)", errs.ErrInvalidArgument)
	}
	if err := validatePinnedVersion("converter name", plan.ConverterName); err != nil {
		return err
	}
	if err := validatePinnedVersion("converter version", plan.ConverterVersion); err != nil {
		return err
	}
	if err := validatePinnedVersion("PyTorch version", plan.PyTorchVersion); err != nil {
		return err
	}
	return nil
}

func validatePinnedVersion(field, value string) error {
	version := strings.TrimSpace(value)
	if version == "" {
		return fmt.Errorf("%w: %s is required for an external PyTorch converter", errs.ErrInvalidArgument, field)
	}
	lower := strings.ToLower(version)
	if strings.ContainsAny(version, " \t\r\n*") || lower == "latest" || lower == "head" ||
		lower == "main" || lower == "master" || lower == "current" {
		return fmt.Errorf("%w: %s %q is not a pinned version", errs.ErrInvalidArgument, field, value)
	}
	return nil
}

func hasPathExtension(path, extension string) bool {
	return strings.EqualFold(filepath.Ext(path), extension)
}

// PyTorchConversionPathwayDefinition mendokumentasikan batas satu jalur
// konversi. Ini bukan klaim bahwa core mengeksekusi sumber jalurnya.
type PyTorchConversionPathwayDefinition struct {
	Pathway                   PyTorchConversionPath `json:"pathway"`
	SourceBoundary            string                `json:"source_boundary"`
	OutputFormat              string                `json:"output_format"`
	CoreParsesSource          bool                  `json:"core_parses_source"`
	ExternalExecutionRequired bool                  `json:"external_execution_required"`
	Notes                     string                `json:"notes"`
}

var pytorchConversionPathways = []PyTorchConversionPathwayDefinition{
	{
		Pathway:                   PyTorchConversionStateDictSafetensors,
		SourceBoundary:            "safetensors",
		OutputFormat:              "safetensors",
		CoreParsesSource:          true,
		ExternalExecutionRequired: false,
		Notes:                     "Core hanya menganalisis Safetensors yang terikat dan tervalidasi; format bobot lain ditolak.",
	},
	{
		Pathway:                   PyTorchConversionSupportedONNX,
		SourceBoundary:            "onnx",
		OutputFormat:              "onnx",
		CoreParsesSource:          true,
		ExternalExecutionRequired: false,
		Notes:                     "Core hanya menganalisis subset ONNX yang terdaftar; operator di luar matriks ditolak.",
	},
	{
		Pathway:                   PyTorchConversionAuditedExternalConverter,
		SourceBoundary:            "handled outside core",
		OutputFormat:              "safetensors",
		CoreParsesSource:          false,
		ExternalExecutionRequired: true,
		Notes:                     "Converter terpisah dengan versi terpin dan pengakuan eksekusi terpercaya menghasilkan Safetensors; core tidak membuka sumbernya.",
	},
}

// PyTorchConversionPathways mengembalikan salinan definisi jalur yang didukung.
func PyTorchConversionPathways() []PyTorchConversionPathwayDefinition {
	result := make([]PyTorchConversionPathwayDefinition, len(pytorchConversionPathways))
	copy(result, pytorchConversionPathways)
	return result
}

// PyTorchConvertedArtifactReport merangkum artefak hasil konversi yang telah
// divalidasi secara independen oleh parser GoTorch yang terikat. Laporan ini
// membuktikan validitas format dan batas sumber daya, bukan provenansi,
// tanda tangan, kualitas model, atau kebenaran semantik converter.
type PyTorchConvertedArtifactReport struct {
	Pathway     PyTorchConversionPath `json:"pathway"`
	Artifact    string                `json:"artifact"`
	TensorCount int                   `json:"tensor_count"`
	TensorNames []string              `json:"tensor_names,omitempty"`
	NodeCount   int                   `json:"node_count,omitempty"`
	DTypeCounts map[string]int        `json:"dtype_counts,omitempty"`
}

// ValidateConvertedPyTorchArtifact memvalidasi rencana dan lalu menganalisis
// hanya OutputArtifact dengan parser format yang sesuai. Fungsi ini tidak
// membuka SourceArtifact, sehingga payload pickle pada jalur converter
// eksternal tidak pernah dideerialisasi oleh core GoTorch.
func ValidateConvertedPyTorchArtifact(
	plan PyTorchConversionPlan,
	safetensorsLimits SafetensorsLimits,
	onnxLimits ONNXLimits,
) (PyTorchConvertedArtifactReport, error) {
	if err := plan.Validate(); err != nil {
		return PyTorchConvertedArtifactReport{}, err
	}
	report := PyTorchConvertedArtifactReport{
		Pathway:     plan.Pathway,
		Artifact:    strings.TrimSpace(plan.OutputArtifact),
		DTypeCounts: make(map[string]int),
	}
	switch plan.Pathway {
	case PyTorchConversionSupportedONNX:
		model, err := ImportONNX(report.Artifact, onnxLimits)
		if err != nil {
			return PyTorchConvertedArtifactReport{}, err
		}
		report.TensorNames = model.InitializerNames()
		report.TensorCount = len(report.TensorNames)
		report.NodeCount = len(model.NodesCopy())
		for _, name := range report.TensorNames {
			valueDType, ok := model.ValueDType(name)
			if ok {
				report.DTypeCounts[valueDType.String()]++
			}
		}
		if err := model.Close(); err != nil {
			return PyTorchConvertedArtifactReport{}, err
		}
	default:
		file, err := ReadSafetensorsFile(report.Artifact, safetensorsLimits)
		if err != nil {
			return PyTorchConvertedArtifactReport{}, err
		}
		report.TensorNames = file.Names()
		report.TensorCount = len(report.TensorNames)
		for _, name := range report.TensorNames {
			metadata, ok := file.Metadata(name)
			if ok {
				report.DTypeCounts[metadata.DType.String()]++
			}
		}
	}
	return report, nil
}

// MarshalStateDictSafetensors menyandikan salinan state dict GoTorch yang ada
// menjadi satu file Safetensors yang terikat. Fungsi ini adalah jalur aman
// untuk menerbitkan bobot yang sudah berada di memori GoTorch; fungsi ini
// tidak membaca checkpoint PyTorch.
func MarshalStateDictSafetensors(state *nn.StateDict, metadata map[string]string, limits SafetensorsLimits) ([]byte, error) {
	entries, err := stateDictSafetensorsEntries(state)
	if err != nil {
		return nil, err
	}
	data, marshalErr := MarshalSafetensors(entries, metadata, limits)
	closeErr := closeSafetensorsEntries(entries)
	if marshalErr != nil {
		return nil, errors.Join(marshalErr, closeErr)
	}
	if closeErr != nil {
		return nil, closeErr
	}
	return data, nil
}

// WriteStateDictSafetensorsFile menulis state dict GoTorch sebagai artefak
// Safetensors secara atomik melalui writer terikat yang sudah ada.
func WriteStateDictSafetensorsFile(path string, state *nn.StateDict, metadata map[string]string, limits SafetensorsLimits) error {
	entries, err := stateDictSafetensorsEntries(state)
	if err != nil {
		return err
	}
	writeErr := WriteSafetensorsFile(path, entries, metadata, limits)
	closeErr := closeSafetensorsEntries(entries)
	return errors.Join(writeErr, closeErr)
}

func stateDictSafetensorsEntries(state *nn.StateDict) ([]SafetensorsWriteEntry, error) {
	if state == nil {
		return nil, fmt.Errorf("%w: nil state dict", errs.ErrInvalidArgument)
	}
	names := state.Names()
	if len(names) == 0 {
		return nil, fmt.Errorf("%w: state dict has no tensors to convert", errs.ErrInvalidArgument)
	}
	entries := make([]SafetensorsWriteEntry, 0, len(names))
	for _, name := range names {
		value, err := state.Get(name)
		if err != nil {
			_ = closeSafetensorsEntries(entries)
			return nil, fmt.Errorf("copy state tensor %q: %w", name, err)
		}
		entries = append(entries, SafetensorsWriteEntry{Name: name, Tensor: value})
	}
	return entries, nil
}

func closeSafetensorsEntries(entries []SafetensorsWriteEntry) error {
	var joined error
	for _, entry := range entries {
		if entry.Tensor != nil {
			joined = errors.Join(joined, entry.Tensor.Close())
		}
	}
	return joined
}
