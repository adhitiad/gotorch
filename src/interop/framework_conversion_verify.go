package interop

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// FrameworkConversionVerificationOptions menetapkan batas pembacaan saat
// record konversi framework diverifikasi terhadap berkas nyata.
type FrameworkConversionVerificationOptions struct {
	Limits            ArtifactContractLimits `json:"limits"`
	SafetensorsLimits SafetensorsLimits      `json:"safetensors_limits"`
}

// DefaultFrameworkConversionVerificationOptions mengembalikan batas konservatif.
func DefaultFrameworkConversionVerificationOptions() FrameworkConversionVerificationOptions {
	return FrameworkConversionVerificationOptions{
		Limits:            DefaultArtifactContractLimits(),
		SafetensorsLimits: DefaultSafetensorsLimits(),
	}
}

func (o FrameworkConversionVerificationOptions) validate() error {
	if err := o.Limits.Validate(); err != nil {
		return err
	}
	return o.SafetensorsLimits.Validate()
}

// FrameworkConversionVerificationReport merangkum hasil verifikasi record
// framework: seluruh berkas sumber terverifikasi digestnya, dan keluaran
// SafeTensors dicocokkan dengan manifest tensor kanonik.
type FrameworkConversionVerificationReport struct {
	RecordID         string `json:"record_id"`
	Framework        string `json:"framework"`
	OutputArtifact   string `json:"output_artifact"`
	OutputSHA256     string `json:"output_sha256"`
	OutputSizeBytes  int64  `json:"output_size_bytes"`
	SourceFileCount  int    `json:"source_file_count"`
	SourceTotalBytes int64  `json:"source_total_bytes"`
	TensorCount      int    `json:"tensor_count"`
	MappingCount     int    `json:"mapping_count"`
	SkippedKeyCount  int    `json:"skipped_key_count"`
}

// VerifyFrameworkConversionRecord memvalidasi record lalu memverifikasi berkas
// sumber dan keluaran tanpa runtime framework asal: setiap berkas sumber di
// bawah sourceDir di-hash ulang dan dicocokkan dengan record, keluaran
// di-hash ulang, dibuka dengan parser SafeTensors terikat, dan setiap tensor
// kanonik dicocokkan nama, dtype, bentuk, dan ukuran payloadnya. Jalur sumber
// tidak pernah dibuka sebagai payload selain hashing byte.
func VerifyFrameworkConversionRecord(
	record FrameworkConversionRecord,
	sourceDir string,
	outputPath string,
	options FrameworkConversionVerificationOptions,
) (FrameworkConversionVerificationReport, error) {
	if err := options.validate(); err != nil {
		return FrameworkConversionVerificationReport{}, err
	}
	if err := record.Validate(options.Limits); err != nil {
		return FrameworkConversionVerificationReport{}, err
	}
	sourceDir = strings.TrimSpace(sourceDir)
	if sourceDir == "" {
		return FrameworkConversionVerificationReport{}, fmt.Errorf("%w: framework conversion source directory is required", errs.ErrInvalidArgument)
	}
	outputPath = strings.TrimSpace(outputPath)
	if outputPath == "" {
		return FrameworkConversionVerificationReport{}, fmt.Errorf("%w: framework conversion output path is required", errs.ErrInvalidArgument)
	}
	if filepath.Base(outputPath) != record.Output.Artifact {
		return FrameworkConversionVerificationReport{}, fmt.Errorf("%w: framework conversion output %q does not match declared artifact %q", errs.ErrInvalidArgument, filepath.Base(outputPath), record.Output.Artifact)
	}
	digest, size, err := hashPyTorchConversionFile(outputPath, options.Limits.MaxTotalBytes)
	if err != nil {
		return FrameworkConversionVerificationReport{}, err
	}
	if size != record.Output.SizeBytes {
		return FrameworkConversionVerificationReport{}, fmt.Errorf("%w: framework conversion output size %d does not match record %d", errs.ErrInvalidArgument, size, record.Output.SizeBytes)
	}
	if digest != record.Output.SHA256 {
		return FrameworkConversionVerificationReport{}, fmt.Errorf("%w: framework conversion output digest does not match record", errs.ErrInvalidArgument)
	}
	total, err := verifyFrameworkConversionSource(record, sourceDir, options.Limits.MaxTotalBytes)
	if err != nil {
		return FrameworkConversionVerificationReport{}, err
	}
	if err := verifySafetensorsTensorPayloads(record.TensorManifest.Tensors, outputPath, options.SafetensorsLimits); err != nil {
		return FrameworkConversionVerificationReport{}, err
	}
	return FrameworkConversionVerificationReport{
		RecordID:         record.RecordID,
		Framework:        string(record.Parameters.Framework),
		OutputArtifact:   record.Output.Artifact,
		OutputSHA256:     digest,
		OutputSizeBytes:  size,
		SourceFileCount:  len(record.Source.Files),
		SourceTotalBytes: total,
		TensorCount:      len(record.TensorManifest.Tensors),
		MappingCount:     len(record.NameMappings),
		SkippedKeyCount:  len(record.SkippedKeys),
	}, nil
}

// verifyFrameworkConversionSource menghitung ulang ukuran dan digest setiap
// berkas sumber yang dideklarasikan dan memastikan tidak ada yang lolos dari
// direktori sumber.
func verifyFrameworkConversionSource(record FrameworkConversionRecord, sourceDir string, maxBytes int64) (int64, error) {
	info, err := os.Stat(sourceDir)
	if err != nil {
		return 0, fmt.Errorf("%w: stat framework conversion source directory failed", errs.ErrInvalidState)
	}
	if !info.IsDir() {
		return 0, fmt.Errorf("%w: framework conversion source %q is not a directory", errs.ErrInvalidArgument, filepath.Base(sourceDir))
	}
	absDir, err := filepath.Abs(sourceDir)
	if err != nil {
		return 0, fmt.Errorf("%w: resolve framework conversion source directory failed", errs.ErrInvalidState)
	}
	var total int64
	for _, file := range record.Source.Files {
		joined := filepath.Join(absDir, filepath.FromSlash(file.Name))
		rel, err := filepath.Rel(absDir, joined)
		if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			return 0, fmt.Errorf("%w: framework conversion source file %q escapes the source directory", errs.ErrInvalidArgument, file.Name)
		}
		digest, size, err := hashPyTorchConversionFile(joined, maxBytes)
		if err != nil {
			return 0, err
		}
		if size != file.SizeBytes || digest != file.SHA256 {
			return 0, fmt.Errorf("%w: framework conversion source file %q does not match the recorded size or digest", errs.ErrInvalidArgument, file.Name)
		}
		total += size
	}
	return total, nil
}
