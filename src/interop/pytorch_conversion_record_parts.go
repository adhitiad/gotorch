package interop

import (
	"fmt"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// PyTorchConversionSource mendeskripsikan artefak sumber: nama berkas polos,
// produser dan versinya, dialek terverifikasi, ukuran, serta digest isi.
// Ukuran dan digest diverifikasi ulang oleh Go bila berkas sumber tersedia.
type PyTorchConversionSource struct {
	Artifact        string               `json:"artifact"`
	Producer        string               `json:"producer"`
	ProducerVersion string               `json:"producer_version"`
	Dialect         PyTorchSourceDialect `json:"dialect"`
	SizeBytes       int64                `json:"size_bytes"`
	SHA256          string               `json:"sha256"`
}

// Validate memeriksa deskripsi sumber.
func (s PyTorchConversionSource) Validate(limits ArtifactContractLimits) error {
	if err := validateShardFileName(s.Artifact); err != nil {
		return err
	}
	if err := validateArtifactContractString(s.Producer, limits.MaxStringBytes, "PyTorch source producer", false); err != nil {
		return err
	}
	if err := validatePinnedVersion("PyTorch producer version", s.ProducerVersion); err != nil {
		return err
	}
	if err := s.Dialect.Validate(); err != nil {
		return err
	}
	if !s.Dialect.convertible() {
		return fmt.Errorf("%w: PyTorch source dialect %q is not a convertible checkpoint dialect", errs.ErrUnsupportedOperation, string(s.Dialect))
	}
	if s.SizeBytes <= 0 {
		return fmt.Errorf("%w: PyTorch source size must be positive", errs.ErrInvalidArgument)
	}
	if err := validateArtifactDigestField(s.SHA256, "PyTorch source sha256"); err != nil {
		return err
	}
	if s.SHA256 == "" {
		return fmt.Errorf("%w: PyTorch source sha256 is required", errs.ErrInvalidArgument)
	}
	return nil
}

// PyTorchConversionOutput mendeskripsikan artefak keluaran tunggal: nama
// berkas polos, identitas, format dan versi format konten, ukuran, digest,
// serta status determinisme. Metadata yang tidak deterministik dilaporkan
// terpisah, tidak disembunyikan di dalam digest.
type PyTorchConversionOutput struct {
	Artifact                 string           `json:"artifact"`
	ArtifactID               string           `json:"artifact_id"`
	Format                   ArtifactFormatID `json:"format"`
	FormatVersion            string           `json:"format_version"`
	SizeBytes                int64            `json:"size_bytes"`
	SHA256                   string           `json:"sha256"`
	Deterministic            bool             `json:"deterministic"`
	NondeterministicMetadata []string         `json:"nondeterministic_metadata,omitempty"`
}

// Validate memeriksa deskripsi keluaran. Konversi PyTorch wajib menghasilkan
// satu kontainer SafeTensors; keluaran ter-shard dan format native belum
// tercakup kontrak record ini.
func (o PyTorchConversionOutput) Validate(limits ArtifactContractLimits) error {
	if err := validateShardFileName(o.Artifact); err != nil {
		return err
	}
	if err := validateArtifactIdentifier(o.ArtifactID, limits.MaxStringBytes, "PyTorch output artifact_id"); err != nil {
		return err
	}
	if err := o.Format.Validate(); err != nil {
		return err
	}
	if o.Format != ArtifactFormatSafetensors {
		return fmt.Errorf("%w: PyTorch conversion record requires a SafeTensors output, got %q", errs.ErrUnsupportedOperation, o.Format)
	}
	if _, err := parseArtifactFormatVersion(o.Format, o.FormatVersion); err != nil {
		return err
	}
	if o.SizeBytes <= 0 {
		return fmt.Errorf("%w: PyTorch output size must be positive", errs.ErrInvalidArgument)
	}
	if err := validateArtifactDigestField(o.SHA256, "PyTorch output sha256"); err != nil {
		return err
	}
	if o.SHA256 == "" {
		return fmt.Errorf("%w: PyTorch output sha256 is required", errs.ErrInvalidArgument)
	}
	if !o.Deterministic && len(o.NondeterministicMetadata) == 0 {
		return fmt.Errorf("%w: nondeterministic PyTorch output must report the nondeterministic metadata it carries", errs.ErrInvalidArgument)
	}
	if o.Deterministic && len(o.NondeterministicMetadata) > 0 {
		return fmt.Errorf("%w: deterministic PyTorch output must not declare nondeterministic metadata", errs.ErrInvalidArgument)
	}
	for _, field := range o.NondeterministicMetadata {
		if err := validateArtifactToken(field, limits.MaxStringBytes, "PyTorch nondeterministic metadata field"); err != nil {
			return err
		}
	}
	if !strictlyAscendingArtifactStrings(o.NondeterministicMetadata) {
		return fmt.Errorf("%w: PyTorch nondeterministic metadata fields must be sorted and unique", errs.ErrInvalidArgument)
	}
	return nil
}

// PyTorchConversionDependency adalah satu dependensi converter yang ter-pin.
// Digest opsional menunjuk artefak distribusi yang dipakai operator.
type PyTorchConversionDependency struct {
	Name    string `json:"name"`
	Version string `json:"version"`
	SHA256  string `json:"sha256,omitempty"`
}

// Validate memeriksa satu dependensi ter-pin.
func (d PyTorchConversionDependency) Validate(limits ArtifactContractLimits) error {
	if err := validateArtifactToken(d.Name, limits.MaxStringBytes, "PyTorch conversion dependency name"); err != nil {
		return err
	}
	if err := validatePinnedVersion("PyTorch conversion dependency version", d.Version); err != nil {
		return err
	}
	return validateArtifactDigestField(d.SHA256, "PyTorch conversion dependency sha256")
}

// PyTorchConverterIdentity mengidentifikasi converter yang dijalankan
// operator: nama, versi, digest entry point, lisensi, runtime, digest lock
// dependensi, dan daftar dependensi ter-pin. Identitas ini adalah deklarasi,
// bukan tanda tangan dan bukan bukti bahwa converter aman.
type PyTorchConverterIdentity struct {
	Name                 string                        `json:"name"`
	Version              string                        `json:"version"`
	SHA256               string                        `json:"sha256"`
	License              string                        `json:"license"`
	Runtime              PyTorchConverterRuntime       `json:"runtime"`
	DependencyLockSHA256 string                        `json:"dependency_lock_sha256"`
	Dependencies         []PyTorchConversionDependency `json:"dependencies"`
}

// Validate memeriksa identitas converter dan konsistensi dependensi.
func (c PyTorchConverterIdentity) Validate(limits ArtifactContractLimits, pytorchVersion string) error {
	if err := validateArtifactToken(c.Name, limits.MaxStringBytes, "PyTorch converter name"); err != nil {
		return err
	}
	if err := validatePinnedVersion("PyTorch converter version", c.Version); err != nil {
		return err
	}
	if err := validateArtifactDigestField(c.SHA256, "PyTorch converter sha256"); err != nil {
		return err
	}
	if c.SHA256 == "" {
		return fmt.Errorf("%w: PyTorch converter sha256 is required", errs.ErrInvalidArgument)
	}
	if err := validateArtifactContractString(c.License, limits.MaxStringBytes, "PyTorch converter license", false); err != nil {
		return err
	}
	if strings.TrimSpace(c.License) != c.License {
		return fmt.Errorf("%w: PyTorch converter license has surrounding whitespace", errs.ErrInvalidArgument)
	}
	if err := c.Runtime.Validate(); err != nil {
		return err
	}
	if err := validateArtifactDigestField(c.DependencyLockSHA256, "PyTorch converter dependency_lock_sha256"); err != nil {
		return err
	}
	if c.DependencyLockSHA256 == "" {
		return fmt.Errorf("%w: PyTorch converter dependency lock digest is required", errs.ErrInvalidArgument)
	}
	if len(c.Dependencies) == 0 || len(c.Dependencies) > 64 {
		return &ResourceLimitError{Limit: "pytorch_converter_dependencies", Actual: int64(len(c.Dependencies)), Allowed: 64}
	}
	torchPinned := false
	safetensorsPinned := false
	for i, dependency := range c.Dependencies {
		if err := dependency.Validate(limits); err != nil {
			return err
		}
		if i > 0 && c.Dependencies[i-1].Name >= dependency.Name {
			return fmt.Errorf("%w: PyTorch converter dependencies must be sorted by unique name", errs.ErrInvalidArgument)
		}
		switch dependency.Name {
		case "torch":
			torchPinned = dependency.Version == pytorchVersion
		case "safetensors":
			safetensorsPinned = true
		}
	}
	if !torchPinned {
		return fmt.Errorf("%w: PyTorch converter dependencies must pin torch at the declared PyTorch version %q", errs.ErrInvalidArgument, pytorchVersion)
	}
	if !safetensorsPinned {
		return fmt.Errorf("%w: PyTorch converter dependencies must pin safetensors", errs.ErrInvalidArgument)
	}
	return nil
}

// PyTorchConversionTrust mencatat pengakuan operator dan lingkungan
// eksekusi. Lingkungan yang terpisah bukan sandbox OS; GoTorch tidak dapat
// memverifikasi deklarasi ini.
type PyTorchConversionTrust struct {
	Level                PyTorchConversionTrustLevel  `json:"level"`
	OperatorAcknowledged bool                         `json:"operator_acknowledged"`
	Environment          PyTorchConversionEnvironment `json:"environment"`
}

// Validate memeriksa pengakuan kepercayaan operator.
func (t PyTorchConversionTrust) Validate() error {
	if err := t.Level.Validate(); err != nil {
		return err
	}
	if !t.OperatorAcknowledged {
		return fmt.Errorf("%w: PyTorch conversion requires explicit operator trust acknowledgement (not an OS sandbox)", errs.ErrInvalidArgument)
	}
	return t.Environment.Validate()
}

// PyTorchConversionParameters mencatat parameter konversi yang mempengaruhi
// keluaran. Nilai wajib dipilih agar perilaku konverter tidak implisit:
// pemetaan perangkat CPU, byte-order little, alias dipertahankan, dan state
// optimizer dibuang sambil dilaporkan.
type PyTorchConversionParameters struct {
	Pathway             PyTorchConversionPath `json:"pathway"`
	PyTorchVersion      string                `json:"pytorch_version"`
	MapLocation         string                `json:"map_location"`
	TargetByteOrder     string                `json:"target_byte_order"`
	PreserveAliases     bool                  `json:"preserve_aliases"`
	StripOptimizerState bool                  `json:"strip_optimizer_state"`
}

// Validate memeriksa parameter konversi.
func (p PyTorchConversionParameters) Validate() error {
	if err := p.Pathway.Validate(); err != nil {
		return err
	}
	if p.Pathway != PyTorchConversionAuditedExternalConverter {
		return fmt.Errorf("%w: a conversion record describes an operator-invoked external conversion, got pathway %q", errs.ErrUnsupportedOperation, p.Pathway)
	}
	if err := validatePinnedVersion("PyTorch version", p.PyTorchVersion); err != nil {
		return err
	}
	if p.MapLocation != "cpu" {
		return fmt.Errorf("%w: PyTorch conversion map_location must be \"cpu\", got %q", errs.ErrInvalidArgument, p.MapLocation)
	}
	if p.TargetByteOrder != "little" {
		return fmt.Errorf("%w: PyTorch conversion target_byte_order must be \"little\", got %q", errs.ErrInvalidArgument, p.TargetByteOrder)
	}
	if !p.PreserveAliases {
		return fmt.Errorf("%w: PyTorch conversion must preserve tensor aliases", errs.ErrUnsupportedOperation)
	}
	if !p.StripOptimizerState {
		return fmt.Errorf("%w: PyTorch conversion must not carry optimizer state into the output", errs.ErrUnsupportedOperation)
	}
	return nil
}

// PyTorchConversionBudgets membatasi konversi dan keluaran. Budget runtime
// hanya dapat ditegakkan oleh proses converter; Go menegakkan budget ukuran,
// jumlah berkas, jumlah tensor, dan jumlah kunci yang dilewati pada record.
type PyTorchConversionBudgets struct {
	MaxSourceBytes int64         `json:"max_source_bytes"`
	MaxOutputBytes int64         `json:"max_output_bytes"`
	MaxTensorCount int           `json:"max_tensor_count"`
	MaxSkippedKeys int           `json:"max_skipped_keys"`
	MaxOutputFiles int           `json:"max_output_files"`
	MaxRuntime     time.Duration `json:"max_runtime_ns"`
}

// DefaultPyTorchConversionBudgets mengembalikan budget konservatif.
func DefaultPyTorchConversionBudgets() PyTorchConversionBudgets {
	return PyTorchConversionBudgets{
		MaxSourceBytes: 64 << 30,
		MaxOutputBytes: 64 << 30,
		MaxTensorCount: 100000,
		MaxSkippedKeys: 4096,
		MaxOutputFiles: 1,
		MaxRuntime:     2 * time.Hour,
	}
}

// Validate memeriksa seluruh budget konversi positif dan konsisten.
func (b PyTorchConversionBudgets) Validate(limits ArtifactContractLimits) error {
	if b.MaxSourceBytes <= 0 || b.MaxSourceBytes >= maxSafetensorsInt64 {
		return fmt.Errorf("%w: PyTorch conversion source byte budget is invalid", errs.ErrInvalidArgument)
	}
	if b.MaxOutputBytes <= 0 || b.MaxOutputBytes >= maxSafetensorsInt64 {
		return fmt.Errorf("%w: PyTorch conversion output byte budget is invalid", errs.ErrInvalidArgument)
	}
	if b.MaxTensorCount <= 0 || b.MaxTensorCount > limits.MaxTensors {
		return fmt.Errorf("%w: PyTorch conversion tensor budget must be in 1..%d", errs.ErrInvalidArgument, limits.MaxTensors)
	}
	if b.MaxSkippedKeys <= 0 || b.MaxSkippedKeys > 1<<16 {
		return fmt.Errorf("%w: PyTorch conversion skipped-key budget is invalid", errs.ErrInvalidArgument)
	}
	if b.MaxOutputFiles <= 0 || b.MaxOutputFiles > 64 {
		return fmt.Errorf("%w: PyTorch conversion output file budget is invalid", errs.ErrInvalidArgument)
	}
	if b.MaxRuntime <= 0 || b.MaxRuntime > 24*time.Hour {
		return fmt.Errorf("%w: PyTorch conversion runtime budget must be in (0, 24h]", errs.ErrInvalidArgument)
	}
	return nil
}
