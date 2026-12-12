package interop

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// PyTorchConversionVerificationOptions menetapkan batas pembacaan saat record
// konversi diverifikasi terhadap berkas nyata.
type PyTorchConversionVerificationOptions struct {
	Limits            ArtifactContractLimits `json:"limits"`
	SafetensorsLimits SafetensorsLimits      `json:"safetensors_limits"`
}

// DefaultPyTorchConversionVerificationOptions mengembalikan batas konservatif.
func DefaultPyTorchConversionVerificationOptions() PyTorchConversionVerificationOptions {
	return PyTorchConversionVerificationOptions{
		Limits:            DefaultArtifactContractLimits(),
		SafetensorsLimits: DefaultSafetensorsLimits(),
	}
}

func (o PyTorchConversionVerificationOptions) validate() error {
	if err := o.Limits.Validate(); err != nil {
		return err
	}
	return o.SafetensorsLimits.Validate()
}

// PyTorchConversionVerificationReport merangkum hasil verifikasi record
// terhadap berkas keluaran dan sumber. SourceVerified bernilai salah bila
// sumber tidak disertakan; itu bukan kegagalan, tetapi verifikasi digest
// sumber tidak dilakukan.
type PyTorchConversionVerificationReport struct {
	RecordID        string `json:"record_id"`
	OutputArtifact  string `json:"output_artifact"`
	OutputSHA256    string `json:"output_sha256"`
	OutputSizeBytes int64  `json:"output_size_bytes"`
	SourceArtifact  string `json:"source_artifact,omitempty"`
	SourceVerified  bool   `json:"source_verified"`
	TensorCount     int    `json:"tensor_count"`
	SkippedKeyCount int    `json:"skipped_key_count"`
}

// VerifyPyTorchConversionRecord memvalidasi record lalu memverifikasi
// artefak keluaran tanpa mengimpor PyTorch: ukuran dan digest dihitung ulang,
// berkas dibuka dengan parser SafeTensors terikat, dan setiap tensor kanonik
// dicocokkan nama, dtype, bentuk, dan ukuran payload-nya. Bila sourcePath
// diberikan, ukuran dan digest sumber juga dihitung ulang. Jalur sumber tidak
// pernah dibuka sebagai payload: hanya stat dan hash byte.
func VerifyPyTorchConversionRecord(
	record PyTorchConversionRecord,
	sourcePath string,
	outputPath string,
	options PyTorchConversionVerificationOptions,
) (PyTorchConversionVerificationReport, error) {
	if err := options.validate(); err != nil {
		return PyTorchConversionVerificationReport{}, err
	}
	if err := record.Validate(options.Limits); err != nil {
		return PyTorchConversionVerificationReport{}, err
	}
	outputPath = strings.TrimSpace(outputPath)
	if outputPath == "" {
		return PyTorchConversionVerificationReport{}, fmt.Errorf("%w: PyTorch conversion output path is required", errs.ErrInvalidArgument)
	}
	if filepath.Base(outputPath) != record.Output.Artifact {
		return PyTorchConversionVerificationReport{}, fmt.Errorf("%w: PyTorch conversion output %q does not match declared artifact %q", errs.ErrInvalidArgument, filepath.Base(outputPath), record.Output.Artifact)
	}
	digest, size, err := hashPyTorchConversionFile(outputPath, options.Limits.MaxTotalBytes)
	if err != nil {
		return PyTorchConversionVerificationReport{}, err
	}
	if size != record.Output.SizeBytes {
		return PyTorchConversionVerificationReport{}, fmt.Errorf("%w: PyTorch conversion output size %d does not match record %d", errs.ErrInvalidArgument, size, record.Output.SizeBytes)
	}
	if digest != record.Output.SHA256 {
		return PyTorchConversionVerificationReport{}, fmt.Errorf("%w: PyTorch conversion output digest does not match record", errs.ErrInvalidArgument)
	}
	report := PyTorchConversionVerificationReport{
		RecordID:        record.RecordID,
		OutputArtifact:  record.Output.Artifact,
		OutputSHA256:    digest,
		OutputSizeBytes: size,
		SkippedKeyCount: len(record.SkippedKeys),
	}
	if sourcePath = strings.TrimSpace(sourcePath); sourcePath != "" {
		sourceDigest, sourceSize, err := hashPyTorchConversionFile(sourcePath, options.Limits.MaxTotalBytes)
		if err != nil {
			return PyTorchConversionVerificationReport{}, err
		}
		if filepath.Base(sourcePath) != record.Source.Artifact {
			return PyTorchConversionVerificationReport{}, fmt.Errorf("%w: PyTorch conversion source %q does not match declared artifact %q", errs.ErrInvalidArgument, filepath.Base(sourcePath), record.Source.Artifact)
		}
		if sourceSize != record.Source.SizeBytes || sourceDigest != record.Source.SHA256 {
			return PyTorchConversionVerificationReport{}, fmt.Errorf("%w: PyTorch conversion source does not match the recorded size or digest", errs.ErrInvalidArgument)
		}
		report.SourceArtifact = record.Source.Artifact
		report.SourceVerified = true
	}
	if err := verifyPyTorchConversionTensors(record, outputPath, options.SafetensorsLimits); err != nil {
		return PyTorchConversionVerificationReport{}, err
	}
	report.TensorCount = len(record.TensorManifest.Tensors)
	return report, nil
}

func hashPyTorchConversionFile(path string, maxBytes int64) (string, int64, error) {
	file, err := os.Open(path)
	if err != nil {
		return "", 0, fmt.Errorf("%w: open PyTorch conversion file failed", errs.ErrInvalidState)
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return "", 0, fmt.Errorf("%w: stat PyTorch conversion file failed", errs.ErrInvalidState)
	}
	if !info.Mode().IsRegular() {
		return "", 0, fmt.Errorf("%w: PyTorch conversion path %q is not a regular file", errs.ErrInvalidArgument, filepath.Base(path))
	}
	if info.Size() > maxBytes {
		return "", 0, &ResourceLimitError{Limit: "pytorch_conversion_file_bytes", Actual: info.Size(), Allowed: maxBytes}
	}
	hasher := sha256.New()
	written, err := io.Copy(hasher, io.LimitReader(file, maxBytes+1))
	if err != nil {
		return "", 0, fmt.Errorf("%w: read PyTorch conversion file failed", errs.ErrInvalidState)
	}
	if written != info.Size() {
		return "", 0, fmt.Errorf("%w: PyTorch conversion file changed while being read", errs.ErrInvalidState)
	}
	return "sha256:" + hex.EncodeToString(hasher.Sum(nil)), written, nil
}

func verifyPyTorchConversionTensors(record PyTorchConversionRecord, outputPath string, limits SafetensorsLimits) error {
	return verifySafetensorsTensorPayloads(record.TensorManifest.Tensors, outputPath, limits)
}

// verifySafetensorsTensorPayloads mencocokkan daftar tensor kanonik dengan
// kontainer SafeTensors di disk: nama, dtype, bentuk, dan ukuran payload.
// Dipakai bersama oleh verifier record konversi PyTorch dan framework.
func verifySafetensorsTensorPayloads(tensors []CanonicalTensor, outputPath string, limits SafetensorsLimits) error {
	file, err := ReadSafetensorsFile(outputPath, limits)
	if err != nil {
		return err
	}
	names := file.Names()
	if len(names) != len(tensors) {
		return fmt.Errorf("%w: SafeTensors file declares %d tensors, record declares %d", errs.ErrInvalidSerialization, len(names), len(tensors))
	}
	for _, tensor := range tensors {
		if !slices.Contains(names, tensor.Name) {
			return fmt.Errorf("%w: SafeTensors file is missing declared tensor %q", errs.ErrInvalidSerialization, tensor.Name)
		}
		metadata, ok := file.Metadata(tensor.Name)
		if !ok {
			return fmt.Errorf("%w: SafeTensors metadata for tensor %q is unavailable", errs.ErrInvalidSerialization, tensor.Name)
		}
		if metadata.DType.String() != tensor.DType {
			return fmt.Errorf("%w: tensor %q dtype %q does not match record dtype %q", errs.ErrInvalidSerialization, tensor.Name, metadata.DType.String(), tensor.DType)
		}
		if !slices.Equal(metadata.Shape.Dims(), tensor.Shape) {
			return fmt.Errorf("%w: tensor %q shape does not match record", errs.ErrInvalidSerialization, tensor.Name)
		}
		raw, err := file.Bytes(tensor.Name)
		if err != nil {
			return err
		}
		if int64(len(raw)) != tensor.ByteSize {
			return fmt.Errorf("%w: tensor %q payload is %d bytes, record declares %d", errs.ErrInvalidSerialization, tensor.Name, len(raw), tensor.ByteSize)
		}
	}
	return nil
}
