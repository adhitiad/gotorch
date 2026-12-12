package interop

import (
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// FrameworkConversionRecordSchemaVersion adalah versi skema record konversi
// checkpoint framework eksternal (TASK_40 T40.3). Record mendeskripsikan satu
// konversi array non-eksekusi yang sudah dijalankan operator di luar core;
// GoTorch tidak pernah menjalankan converter maupun membuka sumbernya.
const FrameworkConversionRecordSchemaVersion uint32 = 1

// FrameworkConversionKind mengidentifikasi framework asal checkpoint. Flax
// bepergian sebagai pytree JAX di checkpoint Orbax, sehingga satu kind "jax"
// mencakup JAX/Flax/Orbax sesuai lingkup TASK_40.
type FrameworkConversionKind string

const (
	FrameworkTensorFlow FrameworkConversionKind = "tensorflow"
	FrameworkJAX        FrameworkConversionKind = "jax"
	FrameworkMLX        FrameworkConversionKind = "mlx"
)

// String mengembalikan nama kanonik kind framework.
func (k FrameworkConversionKind) String() string { return string(k) }

// Validate memeriksa apakah kind framework dikenal.
func (k FrameworkConversionKind) Validate() error {
	switch k {
	case FrameworkTensorFlow, FrameworkJAX, FrameworkMLX:
		return nil
	default:
		return fmt.Errorf("%w: unknown framework conversion kind %q", errs.ErrInvalidArgument, string(k))
	}
}

// packageName adalah nama distribusi Python yang dipin converter pada
// framework_version bila converter benar-benar menjalankan runtime framework.
func (k FrameworkConversionKind) packageName() string {
	switch k {
	case FrameworkTensorFlow:
		return "tensorflow"
	case FrameworkJAX:
		return "jax"
	case FrameworkMLX:
		return "mlx"
	default:
		return ""
	}
}

// dialect adalah kosakata dialek sumber tertutup untuk kind ini. Dialek
// diverifikasi converter dari struktur isi, bukan dari ekstensi atau nama
// direktori.
func (k FrameworkConversionKind) dialect() string {
	switch k {
	case FrameworkTensorFlow:
		return "tensorflow_checkpoint_v2"
	case FrameworkJAX:
		return "orbax_standard_checkpoint"
	case FrameworkMLX:
		return "mlx_safetensors_package"
	default:
		return ""
	}
}

// FrameworkConversionParameters mencatat parameter konversi yang memengaruhi
// keluaran untuk satu framework. FrameworkRuntime menyatakan apakah converter
// benar-benar mengimpor runtime framework; ia hanya boleh false untuk MLX,
// yang format pertukarannya adalah paket SafeTensors data-murni sehingga
// converter membacanya tanpa runtime MLX (lihat audit TASK_40 T40.3).
type FrameworkConversionParameters struct {
	Pathway          PyTorchConversionPath   `json:"pathway"`
	Framework        FrameworkConversionKind `json:"framework"`
	FrameworkVersion string                  `json:"framework_version"`
	FrameworkRuntime bool                    `json:"framework_runtime"`
	MapLocation      string                  `json:"map_location"`
	TargetByteOrder  string                  `json:"target_byte_order"`
	PreserveAliases  bool                    `json:"preserve_aliases"`
	LayoutConversion string                  `json:"layout_conversion"`
}

// Validate memeriksa parameter konversi framework.
func (p FrameworkConversionParameters) Validate() error {
	if err := p.Pathway.Validate(); err != nil {
		return err
	}
	if p.Pathway != PyTorchConversionAuditedExternalConverter {
		return fmt.Errorf("%w: a framework conversion record describes an operator-invoked external conversion, got pathway %q", errs.ErrUnsupportedOperation, p.Pathway)
	}
	if err := p.Framework.Validate(); err != nil {
		return err
	}
	if err := validatePinnedVersion("framework version", p.FrameworkVersion); err != nil {
		return err
	}
	if !p.FrameworkRuntime && p.Framework != FrameworkMLX {
		return fmt.Errorf("%w: framework %q conversion requires the pinned framework runtime; only the MLX SafeTensors package may be read as pure data", errs.ErrUnsupportedOperation, p.Framework)
	}
	if p.MapLocation != "cpu" {
		return fmt.Errorf("%w: framework conversion map_location must be \"cpu\", got %q", errs.ErrInvalidArgument, p.MapLocation)
	}
	if p.TargetByteOrder != "little" {
		return fmt.Errorf("%w: framework conversion target_byte_order must be \"little\", got %q", errs.ErrInvalidArgument, p.TargetByteOrder)
	}
	if !p.PreserveAliases {
		return fmt.Errorf("%w: framework conversion must preserve tensor aliases", errs.ErrUnsupportedOperation)
	}
	if p.LayoutConversion != "contiguous_copy_v1" {
		return fmt.Errorf("%w: framework conversion layout_conversion %q is not supported, want \"contiguous_copy_v1\"", errs.ErrUnsupportedOperation, p.LayoutConversion)
	}
	return nil
}

// FrameworkNameMapping mencatat satu pemetaan nama sumber framework ke nama
// tensor kanonik keluaran. Hanya nama yang berubah yang dicatat; nama tanpa
// entri berarti verbatim.
type FrameworkNameMapping struct {
	SourceName    string `json:"source_name"`
	CanonicalName string `json:"canonical_name"`
}

// FrameworkConversionRecord adalah deskripsi deterministik satu konversi
// checkpoint framework eksternal yang sudah dijalankan operator. Seperti
// record PyTorch, ia memuat kedua manifest TASK_38 sehingga keluaran dapat
// divalidasi ulang di Go tanpa runtime framework asal.
type FrameworkConversionRecord struct {
	SchemaVersion  uint32                        `json:"schema_version"`
	RecordID       string                        `json:"record_id"`
	Source         FrameworkConversionSource     `json:"source"`
	Output         PyTorchConversionOutput       `json:"output"`
	Converter      FrameworkConverterIdentity    `json:"converter"`
	Trust          PyTorchConversionTrust        `json:"trust"`
	Parameters     FrameworkConversionParameters `json:"parameters"`
	Budgets        PyTorchConversionBudgets      `json:"budgets"`
	Manifest       ArtifactManifest              `json:"manifest"`
	TensorManifest CanonicalTensorManifest       `json:"tensor_manifest"`
	NameMappings   []FrameworkNameMapping        `json:"name_mappings,omitempty"`
	Aliases        []PyTorchConversionAlias      `json:"aliases,omitempty"`
	SkippedKeys    []PyTorchSkippedKey           `json:"skipped_keys,omitempty"`
}

// Validate memeriksa record konversi framework secara mandiri, termasuk
// konsistensi dialek dengan framework dan pemetaan nama terhadap manifest
// tensor kanonik.
func (r FrameworkConversionRecord) Validate(limits ArtifactContractLimits) error {
	if err := limits.Validate(); err != nil {
		return err
	}
	if r.SchemaVersion == 0 {
		return fmt.Errorf("%w: framework conversion record schema_version is required", errs.ErrInvalidArgument)
	}
	if r.SchemaVersion != FrameworkConversionRecordSchemaVersion {
		return fmt.Errorf("%w: framework conversion record schema_version %d is not supported, want %d", errs.ErrUnsupportedSerializationVersion, r.SchemaVersion, FrameworkConversionRecordSchemaVersion)
	}
	if err := validateArtifactIdentifier(r.RecordID, limits.MaxStringBytes, "framework conversion record_id"); err != nil {
		return err
	}
	if err := r.Parameters.Validate(); err != nil {
		return err
	}
	if err := r.Source.Validate(limits); err != nil {
		return err
	}
	if want := r.Parameters.Framework.dialect(); r.Source.Dialect != want {
		return fmt.Errorf("%w: framework %q source dialect %q does not match the verified dialect %q", errs.ErrInvalidArgument, r.Parameters.Framework, r.Source.Dialect, want)
	}
	if err := r.Output.Validate(limits); err != nil {
		return err
	}
	if err := r.Trust.Validate(); err != nil {
		return err
	}
	if err := r.Converter.Validate(limits, r.Parameters); err != nil {
		return err
	}
	if r.Converter.Runtime != PyTorchConverterRuntimePythonExternal && r.Converter.Runtime != PyTorchConverterRuntimeOtherExternal {
		return fmt.Errorf("%w: framework checkpoint conversion requires an external converter runtime, got %q", errs.ErrUnsupportedOperation, string(r.Converter.Runtime))
	}
	if err := r.Budgets.Validate(limits); err != nil {
		return err
	}
	total, err := r.Source.totalBytes()
	if err != nil {
		return err
	}
	if total > r.Budgets.MaxSourceBytes {
		return &ResourceLimitError{Limit: "framework_conversion_source_bytes", Actual: total, Allowed: r.Budgets.MaxSourceBytes}
	}
	if r.Output.SizeBytes > r.Budgets.MaxOutputBytes {
		return &ResourceLimitError{Limit: "framework_conversion_output_bytes", Actual: r.Output.SizeBytes, Allowed: r.Budgets.MaxOutputBytes}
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
	if err := r.validateNameMappings(limits); err != nil {
		return err
	}
	return nil
}

func (r FrameworkConversionRecord) validateManifests(limits ArtifactContractLimits) error {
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
		return fmt.Errorf("%w: framework conversion output must be a single container file, got %d files", errs.ErrUnsupportedOperation, len(r.Manifest.Files))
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
		return &ResourceLimitError{Limit: "framework_conversion_output_files", Actual: int64(len(r.Manifest.Files)), Allowed: int64(r.Budgets.MaxOutputFiles)}
	}
	if len(r.TensorManifest.Tensors) == 0 {
		return fmt.Errorf("%w: a converted storage artifact must declare at least one tensor", errs.ErrInvalidArgument)
	}
	if len(r.TensorManifest.Tensors) > r.Budgets.MaxTensorCount {
		return &ResourceLimitError{Limit: "framework_conversion_tensors", Actual: int64(len(r.TensorManifest.Tensors)), Allowed: int64(r.Budgets.MaxTensorCount)}
	}
	return nil
}

func (r FrameworkConversionRecord) validateSkippedKeys(limits ArtifactContractLimits) error {
	if len(r.SkippedKeys) > r.Budgets.MaxSkippedKeys {
		return &ResourceLimitError{Limit: "framework_conversion_skipped_keys", Actual: int64(len(r.SkippedKeys)), Allowed: int64(r.Budgets.MaxSkippedKeys)}
	}
	for i, skipped := range r.SkippedKeys {
		if err := validatePyTorchSkippedKey(skipped.Key, limits.MaxStringBytes); err != nil {
			return err
		}
		if err := skipped.Reason.Validate(); err != nil {
			return err
		}
		if i > 0 && r.SkippedKeys[i-1].Key >= skipped.Key {
			return fmt.Errorf("%w: framework skipped keys must be sorted and unique", errs.ErrInvalidArgument)
		}
	}
	return nil
}

func (r FrameworkConversionRecord) validateAliases(limits ArtifactContractLimits) error {
	names := make(map[string]struct{}, len(r.TensorManifest.Tensors))
	for _, tensor := range r.TensorManifest.Tensors {
		names[tensor.Name] = struct{}{}
	}
	for i, alias := range r.Aliases {
		if err := validateArtifactToken(alias.AliasID, limits.MaxStringBytes, "framework conversion alias_id"); err != nil {
			return err
		}
		if i > 0 && r.Aliases[i-1].AliasID >= alias.AliasID {
			return fmt.Errorf("%w: framework conversion aliases must be sorted by unique alias_id", errs.ErrInvalidArgument)
		}
		if len(alias.Tensors) < 2 {
			return fmt.Errorf("%w: framework conversion alias %q must reference at least two tensors", errs.ErrInvalidArgument, alias.AliasID)
		}
		for j, name := range alias.Tensors {
			if _, ok := names[name]; !ok {
				return fmt.Errorf("%w: framework conversion alias %q references undeclared tensor %q", errs.ErrInvalidArgument, alias.AliasID, name)
			}
			if j > 0 && alias.Tensors[j-1] >= name {
				return fmt.Errorf("%w: framework conversion alias %q tensor list must be sorted and unique", errs.ErrInvalidArgument, alias.AliasID)
			}
		}
	}
	return nil
}

func (r FrameworkConversionRecord) validateNameMappings(limits ArtifactContractLimits) error {
	if len(r.NameMappings) > len(r.TensorManifest.Tensors) {
		return fmt.Errorf("%w: framework conversion name mappings outnumber tensors", errs.ErrInvalidArgument)
	}
	names := make(map[string]struct{}, len(r.TensorManifest.Tensors))
	for _, tensor := range r.TensorManifest.Tensors {
		names[tensor.Name] = struct{}{}
	}
	seenCanonical := make(map[string]struct{}, len(r.NameMappings))
	for i, mapping := range r.NameMappings {
		if err := validateFrameworkSourceName(mapping.SourceName, limits.MaxStringBytes); err != nil {
			return err
		}
		if err := validateArtifactContractString(mapping.CanonicalName, limits.MaxStringBytes, "framework mapping canonical_name", false); err != nil {
			return err
		}
		if mapping.SourceName == mapping.CanonicalName {
			return fmt.Errorf("%w: framework name mapping %q is identity and must be omitted", errs.ErrInvalidArgument, mapping.SourceName)
		}
		if i > 0 && r.NameMappings[i-1].SourceName >= mapping.SourceName {
			return fmt.Errorf("%w: framework name mappings must be sorted by unique source_name", errs.ErrInvalidArgument)
		}
		if _, ok := names[mapping.CanonicalName]; !ok {
			return fmt.Errorf("%w: framework name mapping %q references undeclared tensor %q", errs.ErrInvalidArgument, mapping.SourceName, mapping.CanonicalName)
		}
		if _, dup := seenCanonical[mapping.CanonicalName]; dup {
			return fmt.Errorf("%w: framework name mapping canonical_name %q is repeated", errs.ErrInvalidArgument, mapping.CanonicalName)
		}
		seenCanonical[mapping.CanonicalName] = struct{}{}
	}
	return nil
}

// validateFrameworkSourceName menerima nama sumber framework: segmen berisi
// huruf, digit, garis bawah, strip, titik, atau slash pemisah, tanpa segmen
// kosong. Nama sumber tidak pernah menjadi jalur berkas.
func validateFrameworkSourceName(name string, maxBytes int) error {
	if err := validateArtifactContractString(name, maxBytes, "framework mapping source_name", false); err != nil {
		return err
	}
	if strings.ContainsAny(name, "\\") || strings.HasPrefix(name, "/") || strings.HasSuffix(name, "/") {
		return fmt.Errorf("%w: framework mapping source_name %q is not a framework path", errs.ErrInvalidArgument, name)
	}
	for _, segment := range strings.Split(name, "/") {
		if segment == "" {
			return fmt.Errorf("%w: framework mapping source_name %q has an empty segment", errs.ErrInvalidArgument, name)
		}
		for i := 0; i < len(segment); i++ {
			c := segment[i]
			ok := c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' ||
				c == '_' || c == '-' || c == '.' || c == '*'
			if !ok {
				return fmt.Errorf("%w: framework mapping source_name %q contains an unsupported character", errs.ErrInvalidArgument, name)
			}
		}
	}
	return nil
}
