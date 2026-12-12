package interop

import (
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// PyTorchConversionRecordSchemaVersion adalah versi skema record konversi
// checkpoint. Record ini mendeskripsikan satu konversi yang sudah dijalankan
// operator di luar core; ia tidak pernah dijalankan atau dibangkitkan oleh
// loader model.
const PyTorchConversionRecordSchemaVersion uint32 = 1

// PyTorchConversionTrustLevel menyatakan tingkat kepercayaan sumber yang
// diakui operator. Tidak ada level untrusted: sumber tanpa provenansi jelas
// tidak memiliki jalur konversi.
type PyTorchConversionTrustLevel string

const (
	PyTorchConversionTrustLocal    PyTorchConversionTrustLevel = "trusted_local"
	PyTorchConversionTrustIsolated PyTorchConversionTrustLevel = "trusted_isolated"
)

// Validate memeriksa tingkat kepercayaan yang dinyatakan.
func (l PyTorchConversionTrustLevel) Validate() error {
	switch l {
	case PyTorchConversionTrustLocal, PyTorchConversionTrustIsolated:
		return nil
	default:
		return fmt.Errorf("%w: PyTorch conversion trust level %q is not accepted", errs.ErrUnsupportedOperation, string(l))
	}
}

// PyTorchConversionEnvironment menyatakan lingkungan tempat converter
// dijalankan. Nilai ini adalah deklarasi operator tentang lingkungan, bukan
// klaim sandbox keamanan dan bukan verifikasi oleh GoTorch.
type PyTorchConversionEnvironment string

const (
	PyTorchConversionEnvironmentOperatorLocal PyTorchConversionEnvironment = "operator_local"
	PyTorchConversionEnvironmentDedicated     PyTorchConversionEnvironment = "dedicated_environment"
)

// Validate memeriksa lingkungan converter yang dinyatakan.
func (e PyTorchConversionEnvironment) Validate() error {
	switch e {
	case PyTorchConversionEnvironmentOperatorLocal, PyTorchConversionEnvironmentDedicated:
		return nil
	default:
		return fmt.Errorf("%w: PyTorch conversion environment %q is not accepted", errs.ErrInvalidArgument, string(e))
	}
}

// PyTorchSourceDialect adalah dialek serialisasi sumber yang diverifikasi
// converter dari struktur konten dan skema hasil muat, bukan dari ekstensi.
type PyTorchSourceDialect string

const (
	// PyTorchSourceStateDictZip adalah arsip zip torch.save berisi state
	// dict tensor murni.
	PyTorchSourceStateDictZip PyTorchSourceDialect = "torch_zip_state_dict"
	// PyTorchSourceTrainingCheckpointZip adalah arsip zip berisi
	// state_dict plus state optimizer/scheduler/RNG pelatihan.
	PyTorchSourceTrainingCheckpointZip PyTorchSourceDialect = "torch_zip_training_checkpoint"
	// PyTorchSourceLegacyStateDict adalah pickle protokol 2 tanpa zip.
	PyTorchSourceLegacyStateDict PyTorchSourceDialect = "torch_legacy_state_dict"
	// PyTorchSourceModuleObject adalah objek nn.Module terserialisasi.
	// Dialek ini selalu ditolak sebagai masukan konversi.
	PyTorchSourceModuleObject PyTorchSourceDialect = "torch_module_object"
	// PyTorchSourceUnknown adalah dialek yang tidak terverifikasi.
	PyTorchSourceUnknown PyTorchSourceDialect = "unknown"
)

// Validate memeriksa apakah dialek sumber termasuk kosakata tertutup.
func (d PyTorchSourceDialect) Validate() error {
	switch d {
	case PyTorchSourceStateDictZip, PyTorchSourceTrainingCheckpointZip,
		PyTorchSourceLegacyStateDict, PyTorchSourceModuleObject, PyTorchSourceUnknown:
		return nil
	default:
		return fmt.Errorf("%w: unknown PyTorch source dialect %q", errs.ErrInvalidArgument, string(d))
	}
}

// convertible melaporkan apakah dialek boleh menjadi masukan konversi.
func (d PyTorchSourceDialect) convertible() bool {
	switch d {
	case PyTorchSourceStateDictZip, PyTorchSourceTrainingCheckpointZip, PyTorchSourceLegacyStateDict:
		return true
	default:
		return false
	}
}

// PyTorchSkippedKeyReason menjelaskan mengapa satu kunci sumber tidak
// dikonversi. Alasannya adalah kosakata tertutup agar laporan tetap dapat
// diaudit dan tidak memuat pesan bebas yang membocorkan payload.
type PyTorchSkippedKeyReason string

const (
	PyTorchSkippedOptimizerState     PyTorchSkippedKeyReason = "optimizer_state"
	PyTorchSkippedSchedulerState     PyTorchSkippedKeyReason = "scheduler_state"
	PyTorchSkippedRNGState           PyTorchSkippedKeyReason = "rng_state"
	PyTorchSkippedTrainingMetadata   PyTorchSkippedKeyReason = "training_metadata"
	PyTorchSkippedHyperParameters    PyTorchSkippedKeyReason = "hyper_parameters"
	PyTorchSkippedNonTensorLeaf      PyTorchSkippedKeyReason = "non_tensor_leaf"
	PyTorchSkippedUnsupportedDType   PyTorchSkippedKeyReason = "unsupported_dtype"
	PyTorchSkippedUnsupportedStorage PyTorchSkippedKeyReason = "unsupported_storage"
)

// Validate memeriksa apakah alasan kunci yang dilewati dikenal.
func (r PyTorchSkippedKeyReason) Validate() error {
	switch r {
	case PyTorchSkippedOptimizerState, PyTorchSkippedSchedulerState,
		PyTorchSkippedRNGState, PyTorchSkippedTrainingMetadata,
		PyTorchSkippedHyperParameters, PyTorchSkippedNonTensorLeaf,
		PyTorchSkippedUnsupportedDType, PyTorchSkippedUnsupportedStorage:
		return nil
	default:
		return fmt.Errorf("%w: unknown PyTorch skipped-key reason %q", errs.ErrInvalidArgument, string(r))
	}
}

// PyTorchSkippedKey adalah satu kunci sumber yang tidak dikonversi beserta
// alasannya. Kunci adalah jalur titik tanpa separator path, sehingga laporan
// tidak membocorkan lokasi berkas.
type PyTorchSkippedKey struct {
	Key    string                  `json:"key"`
	Reason PyTorchSkippedKeyReason `json:"reason"`
}

// PyTorchConversionAlias mencatat satu grup tensor yang berbagi storage di
// sumber (tied weights). SafeTensors tidak menyimpan alias, sehingga grup ini
// dicatat di record agar dapat dipulihkan saat perakitan model.
type PyTorchConversionAlias struct {
	AliasID string   `json:"alias_id"`
	Tensors []string `json:"tensors"`
}

// PyTorchConversionRecord adalah deskripsi deterministik satu konversi
// PyTorch yang sudah dijalankan. Record memuat manifest TASK_38 (artefak dan
// tensor kanonik) sehingga keluaran dapat divalidasi ulang di Go tanpa
// mengimpor PyTorch, ditambah provenance sumber, parameter, checksum,
// dependensi ter-pin, grup alias, dan kunci yang dilewati.
type PyTorchConversionRecord struct {
	SchemaVersion  uint32                      `json:"schema_version"`
	RecordID       string                      `json:"record_id"`
	Source         PyTorchConversionSource     `json:"source"`
	Output         PyTorchConversionOutput     `json:"output"`
	Converter      PyTorchConverterIdentity    `json:"converter"`
	Trust          PyTorchConversionTrust      `json:"trust"`
	Parameters     PyTorchConversionParameters `json:"parameters"`
	Budgets        PyTorchConversionBudgets    `json:"budgets"`
	Manifest       ArtifactManifest            `json:"manifest"`
	TensorManifest CanonicalTensorManifest     `json:"tensor_manifest"`
	Aliases        []PyTorchConversionAlias    `json:"aliases,omitempty"`
	SkippedKeys    []PyTorchSkippedKey         `json:"skipped_keys,omitempty"`
}

// Validate memeriksa record konversi secara mandiri: skema, provenance,
// identitas converter, kepercayaan, parameter, budget, kedua manifest
// TASK_38, dan konsistensi silang checksum serta daftar tensor.
func (r PyTorchConversionRecord) Validate(limits ArtifactContractLimits) error {
	if err := limits.Validate(); err != nil {
		return err
	}
	if r.SchemaVersion == 0 {
		return fmt.Errorf("%w: PyTorch conversion record schema_version is required", errs.ErrInvalidArgument)
	}
	if r.SchemaVersion != PyTorchConversionRecordSchemaVersion {
		return fmt.Errorf("%w: PyTorch conversion record schema_version %d is not supported, want %d", errs.ErrUnsupportedSerializationVersion, r.SchemaVersion, PyTorchConversionRecordSchemaVersion)
	}
	if err := validateArtifactIdentifier(r.RecordID, limits.MaxStringBytes, "PyTorch conversion record_id"); err != nil {
		return err
	}
	if err := r.Source.Validate(limits); err != nil {
		return err
	}
	if err := r.Output.Validate(limits); err != nil {
		return err
	}
	if err := r.Trust.Validate(); err != nil {
		return err
	}
	if err := r.Parameters.Validate(); err != nil {
		return err
	}
	if err := r.Converter.Validate(limits, r.Parameters.PyTorchVersion); err != nil {
		return err
	}
	if r.Converter.Runtime != PyTorchConverterRuntimePythonExternal && r.Converter.Runtime != PyTorchConverterRuntimeOtherExternal {
		return fmt.Errorf("%w: PyTorch checkpoint conversion requires an external converter runtime, got %q", errs.ErrUnsupportedOperation, string(r.Converter.Runtime))
	}
	if err := r.Budgets.Validate(limits); err != nil {
		return err
	}
	if r.Source.SizeBytes > r.Budgets.MaxSourceBytes {
		return &ResourceLimitError{Limit: "pytorch_conversion_source_bytes", Actual: r.Source.SizeBytes, Allowed: r.Budgets.MaxSourceBytes}
	}
	if r.Output.SizeBytes > r.Budgets.MaxOutputBytes {
		return &ResourceLimitError{Limit: "pytorch_conversion_output_bytes", Actual: r.Output.SizeBytes, Allowed: r.Budgets.MaxOutputBytes}
	}
	if err := r.validateManifests(limits); err != nil {
		return err
	}
	if err := r.validateSkippedKeys(limits); err != nil {
		return err
	}
	if err := r.validateAliases(limits); err != nil {
		return err
	}
	if r.Source.Dialect == PyTorchSourceTrainingCheckpointZip && len(r.SkippedKeys) == 0 {
		return fmt.Errorf("%w: a training checkpoint record must report the optimizer/scheduler/RNG keys it skipped", errs.ErrInvalidArgument)
	}
	return nil
}

func (r PyTorchConversionRecord) validateManifests(limits ArtifactContractLimits) error {
	if err := r.Manifest.Validate(limits); err != nil {
		return err
	}
	if err := r.TensorManifest.Validate(limits); err != nil {
		return err
	}
	if r.Manifest.ArtifactID != r.Output.ArtifactID ||
		r.TensorManifest.ArtifactID != r.Output.ArtifactID {
		return fmt.Errorf("%w: migration manifests and output must share artifact_id %q", errs.ErrInvalidArgument, r.Output.ArtifactID)
	}
	if r.Manifest.Format != r.Output.Format || r.TensorManifest.Format != r.Output.Format {
		return fmt.Errorf("%w: migration manifests and output must share format %q", errs.ErrInvalidArgument, r.Output.Format)
	}
	if r.Manifest.FormatVersion != r.Output.FormatVersion ||
		r.TensorManifest.FormatVersion != r.Output.FormatVersion {
		return fmt.Errorf("%w: migration manifests and output must share format_version %q", errs.ErrInvalidArgument, r.Output.FormatVersion)
	}
	if len(r.Manifest.Files) != 1 {
		return fmt.Errorf("%w: PyTorch conversion output must be a single container file, got %d files", errs.ErrUnsupportedOperation, len(r.Manifest.Files))
	}
	file := r.Manifest.Files[0]
	if file.Name != r.Output.Artifact {
		return fmt.Errorf("%w: migration manifest file %q does not match output artifact %q", errs.ErrInvalidArgument, file.Name, r.Output.Artifact)
	}
	if file.SizeBytes != r.Output.SizeBytes {
		return fmt.Errorf("%w: migration manifest file size %d does not match output size %d", errs.ErrInvalidArgument, file.SizeBytes, r.Output.SizeBytes)
	}
	if file.SHA256 != r.Output.SHA256 {
		return fmt.Errorf("%w: migration manifest file digest does not match output digest", errs.ErrInvalidArgument)
	}
	if !artifactFilesEqual(r.Manifest.Files, r.TensorManifest.Files) {
		return fmt.Errorf("%w: artifact and tensor manifests must declare identical files", errs.ErrInvalidArgument)
	}
	if !artifactArchitectureEqual(r.Manifest.Architecture, r.TensorManifest.Architecture) {
		return fmt.Errorf("%w: artifact and tensor manifests must declare the same architecture", errs.ErrInvalidArgument)
	}
	if len(r.Manifest.Files) > r.Budgets.MaxOutputFiles {
		return &ResourceLimitError{Limit: "pytorch_conversion_output_files", Actual: int64(len(r.Manifest.Files)), Allowed: int64(r.Budgets.MaxOutputFiles)}
	}
	if len(r.TensorManifest.Tensors) == 0 {
		return fmt.Errorf("%w: a converted storage artifact must declare at least one tensor", errs.ErrInvalidArgument)
	}
	if len(r.TensorManifest.Tensors) > r.Budgets.MaxTensorCount {
		return &ResourceLimitError{Limit: "pytorch_conversion_tensors", Actual: int64(len(r.TensorManifest.Tensors)), Allowed: int64(r.Budgets.MaxTensorCount)}
	}
	return nil
}

func (r PyTorchConversionRecord) validateSkippedKeys(limits ArtifactContractLimits) error {
	if len(r.SkippedKeys) > r.Budgets.MaxSkippedKeys {
		return &ResourceLimitError{Limit: "pytorch_conversion_skipped_keys", Actual: int64(len(r.SkippedKeys)), Allowed: int64(r.Budgets.MaxSkippedKeys)}
	}
	for i, skipped := range r.SkippedKeys {
		if err := validatePyTorchSkippedKey(skipped.Key, limits.MaxStringBytes); err != nil {
			return err
		}
		if err := skipped.Reason.Validate(); err != nil {
			return err
		}
		if i > 0 && r.SkippedKeys[i-1].Key >= skipped.Key {
			return fmt.Errorf("%w: PyTorch skipped keys must be sorted and unique", errs.ErrInvalidArgument)
		}
	}
	return nil
}

func (r PyTorchConversionRecord) validateAliases(limits ArtifactContractLimits) error {
	names := make(map[string]struct{}, len(r.TensorManifest.Tensors))
	for _, tensor := range r.TensorManifest.Tensors {
		names[tensor.Name] = struct{}{}
	}
	for i, alias := range r.Aliases {
		if err := validateArtifactToken(alias.AliasID, limits.MaxStringBytes, "PyTorch conversion alias_id"); err != nil {
			return err
		}
		if i > 0 && r.Aliases[i-1].AliasID >= alias.AliasID {
			return fmt.Errorf("%w: PyTorch conversion aliases must be sorted by unique alias_id", errs.ErrInvalidArgument)
		}
		if len(alias.Tensors) < 2 {
			return fmt.Errorf("%w: PyTorch conversion alias %q must reference at least two tensors", errs.ErrInvalidArgument, alias.AliasID)
		}
		for j, name := range alias.Tensors {
			if _, ok := names[name]; !ok {
				return fmt.Errorf("%w: PyTorch conversion alias %q references undeclared tensor %q", errs.ErrInvalidArgument, alias.AliasID, name)
			}
			if j > 0 && alias.Tensors[j-1] >= name {
				return fmt.Errorf("%w: PyTorch conversion alias %q tensor list must be sorted and unique", errs.ErrInvalidArgument, alias.AliasID)
			}
		}
	}
	return nil
}

// validatePyTorchSkippedKey menerima jalur titik tanpa separator path: setiap
// segmen terdiri atas huruf, digit, garis bawah, strip, atau bintang.
func validatePyTorchSkippedKey(key string, maxBytes int) error {
	if err := validateArtifactContractString(key, maxBytes, "PyTorch skipped key", false); err != nil {
		return err
	}
	if strings.TrimSpace(key) != key || strings.ContainsAny(key, `/\`) {
		return fmt.Errorf("%w: PyTorch skipped key %q must be a path-free key", errs.ErrInvalidArgument, key)
	}
	for _, segment := range strings.Split(key, ".") {
		if segment == "" {
			return fmt.Errorf("%w: PyTorch skipped key %q has an empty segment", errs.ErrInvalidArgument, key)
		}
		for i := 0; i < len(segment); i++ {
			c := segment[i]
			ok := c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' ||
				c == '_' || c == '-' || c == '*'
			if !ok {
				return fmt.Errorf("%w: PyTorch skipped key %q contains an unsupported character", errs.ErrInvalidArgument, key)
			}
		}
	}
	return nil
}
