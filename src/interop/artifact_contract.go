package interop

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// Versi skema kontrak artefak kanonik. Kedua manifest (artefak dan tensor)
// berbagi nomor versi ini; perubahan yang mematahkan makna field wajib
// menaikkan versi dan menyediakan jalur migrasi eksplisit, bukan diam-diam.
const (
	ArtifactSchemaVersion                uint32 = 1
	CanonicalTensorManifestSchemaVersion uint32 = ArtifactSchemaVersion
)

// ArtifactKind mengklasifikasikan peran sebuah artefak dalam taksonomi
// TASK_38. Klasifikasi tidak sama dengan format berkas: kuantisasi adalah
// encoding yang bersarang di dalam kontainer storage/graph, dan aset
// asosiasi (config/tokenizer/generation) adalah komponen pendamping.
type ArtifactKind string

const (
	ArtifactKindStorage          ArtifactKind = "storage"
	ArtifactKindGraph            ArtifactKind = "graph"
	ArtifactKindCheckpoint       ArtifactKind = "checkpoint"
	ArtifactKindQuantization     ArtifactKind = "quantization"
	ArtifactKindAssociatedAssets ArtifactKind = "associated-assets"
)

// String mengembalikan nama kanonik jenis artefak.
func (k ArtifactKind) String() string { return string(k) }

// Validate memeriksa apakah jenis artefak termasuk taksonomi tertutup.
func (k ArtifactKind) Validate() error {
	switch k {
	case ArtifactKindStorage, ArtifactKindGraph, ArtifactKindCheckpoint,
		ArtifactKindQuantization, ArtifactKindAssociatedAssets:
		return nil
	default:
		return fmt.Errorf("%w: unknown artifact kind %q", errs.ErrInvalidArgument, string(k))
	}
}

// ArtifactFormatID mengidentifikasi format kontainer dari struktur konten
// yang tervalidasi, bukan dari ekstensi berkas. Nilai-nilai ini adalah
// string yang sama dengan kosakata yang sudah hidup di repo:
// interop.Format (safetensors, native, onnx) dan
// inference.ModelFormat (gguf, safetensors, native, onnx).
type ArtifactFormatID string

const (
	ArtifactFormatSafetensors ArtifactFormatID = "safetensors"
	ArtifactFormatGGUF        ArtifactFormatID = "gguf"
	ArtifactFormatNative      ArtifactFormatID = "native"
	ArtifactFormatONNX        ArtifactFormatID = "onnx"
	// Format storage TASK_39. NPY terdeteksi dari magic kontennya; NPZ
	// (arsip zip berisi entri .npy) dan manifest tensor raw hanya dapat
	// dibuka lewat override eksplisit karena zip generik dan JSON
	// generik bukan bukti format yang kuat.
	ArtifactFormatNPY         ArtifactFormatID = "npy"
	ArtifactFormatNPZ         ArtifactFormatID = "npz"
	ArtifactFormatRawManifest ArtifactFormatID = "raw-manifest"
)

// String mengembalikan nama kanonik format artefak.
func (f ArtifactFormatID) String() string { return string(f) }

// Validate memeriksa apakah format termasuk daftar tertutup yang dapat
// dideteksi oleh kontrak ini. Format checkpoint pickle sengaja tidak
// terdaftar: deteksinya hanya menghasilkan diagnostik ambigu.
func (f ArtifactFormatID) Validate() error {
	switch f {
	case ArtifactFormatSafetensors, ArtifactFormatGGUF, ArtifactFormatNative, ArtifactFormatONNX,
		ArtifactFormatNPY, ArtifactFormatNPZ, ArtifactFormatRawManifest:
		return nil
	default:
		return fmt.Errorf("%w: unknown artifact format %q", errs.ErrInvalidArgument, string(f))
	}
}

// Kind mengembalikan jenis taksonomi untuk format. Format yang tidak
// dikenal mengembalikan false; pemanggil tidak boleh menebak dari ekstensi.
func (f ArtifactFormatID) Kind() (ArtifactKind, bool) {
	switch f {
	case ArtifactFormatSafetensors, ArtifactFormatGGUF, ArtifactFormatNative,
		ArtifactFormatNPY, ArtifactFormatNPZ, ArtifactFormatRawManifest:
		return ArtifactKindStorage, true
	case ArtifactFormatONNX:
		return ArtifactKindGraph, true
	default:
		return "", false
	}
}

// ArtifactVersionRange adalah rentang versi format yang diterima, dalam
// satuan versi numerik format itu sendiri (versi GGUF 2..3, IR ONNX
// 7..10, versi safetensors/native 1).
type ArtifactVersionRange struct {
	Min int64 `json:"min"`
	Max int64 `json:"max"`
}

// Validate memeriksa rentang versi positif dan tidak terbalik.
func (r ArtifactVersionRange) Validate() error {
	if r.Min < 1 || r.Max < r.Min {
		return fmt.Errorf("%w: invalid artifact version range %d..%d", errs.ErrInvalidArgument, r.Min, r.Max)
	}
	return nil
}

// Contains melaporkan apakah versi berada di dalam rentang.
func (r ArtifactVersionRange) Contains(version int64) bool {
	return version >= r.Min && version <= r.Max
}

// ArtifactFormatVersionRange mengembalikan rentang versi yang dikenal
// untuk satu format. Adapter boleh mendukung sub-rentang (mis. hanya
// GGUF 3), tetapi tidak boleh mengklaim versi di luar rentang ini.
func ArtifactFormatVersionRange(format ArtifactFormatID) (ArtifactVersionRange, bool) {
	switch format {
	case ArtifactFormatSafetensors:
		return ArtifactVersionRange{Min: 1, Max: 1}, true
	case ArtifactFormatNative:
		return ArtifactVersionRange{Min: 1, Max: 1}, true
	case ArtifactFormatGGUF:
		return ArtifactVersionRange{Min: 2, Max: 3}, true
	case ArtifactFormatONNX:
		return ArtifactVersionRange{Min: MinONNXIRVersion, Max: MaxONNXIRVersion}, true
	case ArtifactFormatNPY:
		// Versi format NPY adalah nomor mayor format (1.0, 2.0, 3.0);
		// nomor minor wajib 0 dan ditegakkan parser/deteksi NPY.
		return ArtifactVersionRange{Min: 1, Max: 3}, true
	case ArtifactFormatNPZ:
		// Kontainer NPZ tidak memiliki medan versi sendiri; versi 1
		// adalah versi kontrak kontainer GoTorch ini (arsip zip berisi
		// tepat entri .npy berversi yang didukung adapter NPY).
		return ArtifactVersionRange{Min: 1, Max: 1}, true
	case ArtifactFormatRawManifest:
		return ArtifactVersionRange{Min: 1, Max: 1}, true
	default:
		return ArtifactVersionRange{}, false
	}
}

// ArtifactLoadingMode menyatakan bagaimana adapter memmaterialisasi data.
// Nilai ini wajib jujur terhadap implementasi: parser yang menyalin
// seluruh berkas adalah "eager", bukan lazy/mapped.
type ArtifactLoadingMode string

const (
	ArtifactLoadingEager        ArtifactLoadingMode = "eager"
	ArtifactLoadingOnDemand     ArtifactLoadingMode = "on-demand"
	ArtifactLoadingMemoryMapped ArtifactLoadingMode = "memory-mapped"
)

// Validate memeriksa apakah mode pemuatan dikenal.
func (m ArtifactLoadingMode) Validate() error {
	switch m {
	case ArtifactLoadingEager, ArtifactLoadingOnDemand, ArtifactLoadingMemoryMapped:
		return nil
	default:
		return fmt.Errorf("%w: unknown artifact loading mode %q", errs.ErrInvalidArgument, string(m))
	}
}

// ArtifactCapabilities melaporkan kemampuan adapter per tahap secara
// terpisah. Artefak yang dapat dibaca belum tentu dapat dirakit menjadi
// model, dan model yang dapat dirakit belum tentu dapat dieksekusi di
// sini; setiap tahap dilaporkan apa adanya.
type ArtifactCapabilities struct {
	ArtifactReadable bool `json:"artifact_readable"`
	TensorReadable   bool `json:"tensor_readable"`
	ModelAssemblable bool `json:"model_assemblable"`
	Executable       bool `json:"executable"`
	Trainable        bool `json:"trainable"`
	// Decompresses menyatakan bahwa adapter membuka payload terkompresi
	// di dalam artefak. Nilai true mewajibkan budget
	// ArtifactContractLimits.MaxDecompressedBytes yang positif.
	Decompresses bool                `json:"decompresses,omitempty"`
	LoadingMode  ArtifactLoadingMode `json:"loading_mode"`
}

// Validate memeriksa implikasi antar-tahap dan mode pemuatan.
func (c ArtifactCapabilities) Validate() error {
	if err := c.LoadingMode.Validate(); err != nil {
		return err
	}
	if c.Executable && !(c.ArtifactReadable && c.TensorReadable) {
		return fmt.Errorf("%w: executable artifact capability requires readable artifact and tensors", errs.ErrInvalidArgument)
	}
	if c.Trainable && !c.ModelAssemblable {
		return fmt.Errorf("%w: trainable artifact capability requires model assemblability", errs.ErrInvalidArgument)
	}
	if c.ModelAssemblable && !c.ArtifactReadable {
		return fmt.Errorf("%w: model assemblability requires a readable artifact", errs.ErrInvalidArgument)
	}
	if c.Decompresses && !c.ArtifactReadable {
		return fmt.Errorf("%w: decompression capability requires a readable artifact", errs.ErrInvalidArgument)
	}
	return nil
}

// ArtifactDiagnosticCode mengidentifikasi kelas kegagalan artefak secara
// stabil untuk pemanggil programatis.
type ArtifactDiagnosticCode string

const (
	ArtifactDiagnosticUnsupportedFormat  ArtifactDiagnosticCode = "unsupported_format"
	ArtifactDiagnosticUnsupportedVersion ArtifactDiagnosticCode = "unsupported_version"
	ArtifactDiagnosticAmbiguousFormat    ArtifactDiagnosticCode = "ambiguous_format"
	ArtifactDiagnosticMalformed          ArtifactDiagnosticCode = "malformed_artifact"
	ArtifactDiagnosticResourceLimit      ArtifactDiagnosticCode = "resource_limit"
	ArtifactDiagnosticCancelled          ArtifactDiagnosticCode = "cancelled"
	ArtifactDiagnosticClosed             ArtifactDiagnosticCode = "closed"
	ArtifactDiagnosticNotRegistered      ArtifactDiagnosticCode = "not_registered"
)

// Validate memeriksa apakah kode diagnostik dikenal.
func (c ArtifactDiagnosticCode) Validate() error {
	switch c {
	case ArtifactDiagnosticUnsupportedFormat, ArtifactDiagnosticUnsupportedVersion,
		ArtifactDiagnosticAmbiguousFormat, ArtifactDiagnosticMalformed,
		ArtifactDiagnosticResourceLimit, ArtifactDiagnosticCancelled,
		ArtifactDiagnosticClosed, ArtifactDiagnosticNotRegistered:
		return nil
	default:
		return fmt.Errorf("%w: unknown artifact diagnostic code %q", errs.ErrInvalidArgument, string(c))
	}
}

// ArtifactDiagnostic adalah penjelasan kegagalan yang aman dibagikan:
// pesan tidak memuat isi berkas, kredensial, atau path lokal.
type ArtifactDiagnostic struct {
	Code    ArtifactDiagnosticCode `json:"code"`
	Message string                 `json:"message"`
	Format  ArtifactFormatID       `json:"format,omitempty"`
	Version int64                  `json:"version,omitempty"`
}

// Validate memeriksa kode dan pesan diagnostik.
func (d ArtifactDiagnostic) Validate() error {
	if err := d.Code.Validate(); err != nil {
		return err
	}
	if d.Format != "" {
		if err := d.Format.Validate(); err != nil {
			return err
		}
	}
	if err := validateArtifactContractString(d.Message, 512, "artifact diagnostic message", false); err != nil {
		return err
	}
	// Diagnostik tidak boleh membawa URL atau path: keduanya dapat memuat
	// kredensial/nama pengguna dan berada di luar data yang aman dibagikan.
	if strings.ContainsAny(d.Message, `/\`) {
		return fmt.Errorf("%w: artifact diagnostic message must not contain a path separator or URL", errs.ErrInvalidArgument)
	}
	return nil
}

// ArtifactDiagnosticError membungkus satu ArtifactDiagnostic sekaligus
// sentinel errs yang sesuai, sehingga pemanggil dapat memakai errors.Is
// maupun errors.As.
type ArtifactDiagnosticError struct {
	Diagnostic ArtifactDiagnostic
}

// Error mengembalikan ringkasan satu baris diagnostik.
func (e *ArtifactDiagnosticError) Error() string {
	if e == nil {
		return "gotorch: artifact error"
	}
	return fmt.Sprintf("gotorch: artifact %s: %s", e.Diagnostic.Code, e.Diagnostic.Message)
}

// Unwrap memetakan kode diagnostik ke sentinel errs yang stabil.
func (e *ArtifactDiagnosticError) Unwrap() error {
	if e == nil {
		return nil
	}
	switch e.Diagnostic.Code {
	case ArtifactDiagnosticUnsupportedVersion:
		return errs.ErrUnsupportedSerializationVersion
	case ArtifactDiagnosticAmbiguousFormat, ArtifactDiagnosticMalformed:
		return errs.ErrInvalidSerialization
	case ArtifactDiagnosticResourceLimit:
		return errs.ErrResourceExhausted
	case ArtifactDiagnosticCancelled:
		return context.Canceled
	case ArtifactDiagnosticClosed:
		return errs.ErrInvalidState
	default:
		return errs.ErrUnsupportedOperation
	}
}

func newArtifactDiagnosticError(code ArtifactDiagnosticCode, format ArtifactFormatID, version int64, formatText string, args ...any) *ArtifactDiagnosticError {
	diag := ArtifactDiagnostic{
		Code:    code,
		Message: fmt.Sprintf(formatText, args...),
		Format:  format,
		Version: version,
	}
	if err := diag.Validate(); err != nil {
		// Nilai yang disisipkan ke pesan tidak boleh lolos menjadi
		// diagnostik yang membocorkan path, URL, atau kredensial.
		diag = ArtifactDiagnostic{
			Code:    code,
			Message: "artifact diagnostic was redacted",
			Version: version,
		}
		if err := diag.Validate(); err != nil {
			diag = ArtifactDiagnostic{Code: ArtifactDiagnosticMalformed, Message: "artifact diagnostic was redacted"}
		}
	}
	return &ArtifactDiagnosticError{Diagnostic: diag}
}

// ArtifactDetectionEvidence menyatakan dasar penetapan format: bukti
// konten yang terstruktur, atau deklarasi override pemanggil yang belum
// tervalidasi oleh parse penuh adapter.
type ArtifactDetectionEvidence string

const (
	ArtifactEvidenceContent  ArtifactDetectionEvidence = "content"
	ArtifactEvidenceOverride ArtifactDetectionEvidence = "override"
)

// Validate memeriksa apakah bukti deteksi dikenal.
func (e ArtifactDetectionEvidence) Validate() error {
	switch e {
	case ArtifactEvidenceContent, ArtifactEvidenceOverride:
		return nil
	default:
		return fmt.Errorf("%w: unknown artifact detection evidence %q", errs.ErrInvalidArgument, string(e))
	}
}

// ArtifactDetection adalah hasil deteksi format dari konten. Nama berkas
// dan ekstensinya tidak pernah menjadi bukti.
type ArtifactDetection struct {
	Kind       ArtifactKind              `json:"kind"`
	Format     ArtifactFormatID          `json:"format,omitempty"`
	Version    int64                     `json:"version,omitempty"`
	Evidence   ArtifactDetectionEvidence `json:"evidence"`
	Size       int64                     `json:"size,omitempty"`
	Diagnostic *ArtifactDiagnostic       `json:"diagnostic,omitempty"`
}

// Clone mengembalikan salinan bebas alias dari hasil deteksi.
func (d ArtifactDetection) Clone() ArtifactDetection {
	if d.Diagnostic != nil {
		dcopied := *d.Diagnostic
		d.Diagnostic = &dcopied
	}
	return d
}

// ArtifactContractLimits membatasi semua alokasi kontrak artefak:
// deteksi hanya membaca awalan berkas, manifest dibatasi ukurannya,
// tensor manifest dibatasi rank/ukuran dimensi/jumlah elemennya, dan
// adapter wajib melaporkan budget efektifnya lewat ArtifactAdapter.Limits.
//
// MaxDecompressedBytes bernilai nol berarti adapter tidak melakukan
// dekompresi sama sekali; adapter dengan ArtifactCapabilities.Decompresses
// wajib memakai nilai positif. MaxReadTime adalah budget kooperatif per
// operasi adapter: OpenArtifact/InspectArtifact menerapkannya sebagai
// deadline context, sehingga adapter yang memeriksa ctx akan berhenti.
// Nilai itu bukan timer preemptif dan bukan sandbox.
type ArtifactContractLimits struct {
	MaxHeaderBytes       int64         `json:"max_header_bytes"`
	MaxManifestBytes     int64         `json:"max_manifest_bytes"`
	MaxStringBytes       int           `json:"max_string_bytes"`
	MaxFiles             int           `json:"max_files"`
	MaxTensors           int           `json:"max_tensors"`
	MaxRank              int           `json:"max_rank"`
	MaxDimension         int64         `json:"max_dimension"`
	MaxElements          int64         `json:"max_elements"`
	MaxTotalBytes        int64         `json:"max_total_bytes"`
	MaxMetadataBytes     int64         `json:"max_metadata_bytes"`
	MaxParserDepth       int           `json:"max_parser_depth"`
	MaxDecompressedBytes int64         `json:"max_decompressed_bytes"`
	MaxReadTime          time.Duration `json:"max_read_time_ns"`
}

// DefaultArtifactContractLimits mengembalikan batas konservatif lokal.
func DefaultArtifactContractLimits() ArtifactContractLimits {
	return ArtifactContractLimits{
		MaxHeaderBytes:       1 << 20,
		MaxManifestBytes:     1 << 20,
		MaxStringBytes:       4096,
		MaxFiles:             1024,
		MaxTensors:           100000,
		MaxRank:              16,
		MaxDimension:         1 << 40,
		MaxElements:          1 << 40,
		MaxTotalBytes:        1 << 40,
		MaxMetadataBytes:     64 << 10,
		MaxParserDepth:       32,
		MaxDecompressedBytes: 0,
		MaxReadTime:          5 * time.Minute,
	}
}

// Validate memeriksa semua batas kontrak positif dan konsisten.
func (l ArtifactContractLimits) Validate() error {
	if l.MaxHeaderBytes < 8 || l.MaxHeaderBytes >= maxSafetensorsInt64-8 || l.MaxManifestBytes <= 0 || l.MaxManifestBytes >= maxSafetensorsInt64 || l.MaxTotalBytes <= 0 {
		return fmt.Errorf("%w: artifact contract byte limits are invalid", errs.ErrInvalidArgument)
	}
	if l.MaxStringBytes <= 0 || l.MaxFiles <= 0 || l.MaxTensors <= 0 || l.MaxRank <= 0 {
		return fmt.Errorf("%w: artifact contract count limits are invalid", errs.ErrInvalidArgument)
	}
	if l.MaxDimension <= 0 || l.MaxElements <= 0 || l.MaxMetadataBytes <= 0 {
		return fmt.Errorf("%w: artifact contract tensor/metadata limits are invalid", errs.ErrInvalidArgument)
	}
	if l.MaxParserDepth <= 0 || l.MaxParserDepth > 256 {
		return fmt.Errorf("%w: artifact contract parser depth must be in 1..256", errs.ErrInvalidArgument)
	}
	if l.MaxDecompressedBytes < 0 {
		return fmt.Errorf("%w: artifact contract decompression budget must not be negative", errs.ErrInvalidArgument)
	}
	if l.MaxReadTime <= 0 {
		return fmt.Errorf("%w: artifact contract read time budget must be positive", errs.ErrInvalidArgument)
	}
	return nil
}
