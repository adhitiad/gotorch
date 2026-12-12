package interop

import (
	"context"
	"fmt"
	"sort"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// ArtifactLocator menunjukkan berkas lokal yang akan diinspeksi atau
// dibuka. FormatOverride adalah deklarasi pemanggil yang opsional; ia
// tidak pernah mengalahkan bukti konten yang kuat (lihat deteksi).
//
// Kontrak ini tidak memiliki locator remote dan tidak melakukan network
// I/O. Artefak remote harus diunduh dan diverifikasi lebih dulu oleh
// pemanggil; setelah berada di disk, artefak itu tetap diperlakukan
// sebagai input tak tepercaya.
type ArtifactLocator struct {
	Path           string           `json:"path"`
	FormatOverride ArtifactFormatID `json:"format_override,omitempty"`
}

// validateArtifactLocalPath memeriksa path lokal tanpa menyentuh berkas.
// Skema URL ditolak eksplisit supaya kontrak tidak pernah terlihat mampu
// mengambil artefak dari jaringan.
func validateArtifactLocalPath(path string) error {
	if err := validateArtifactContractString(path, 4096, "artifact locator path", false); err != nil {
		return err
	}
	if strings.Contains(path, "://") {
		return fmt.Errorf("%w: remote artifact locator is not supported; download and verify the artifact locally", errs.ErrUnsupportedOperation)
	}
	return nil
}

// Validate memeriksa locator tanpa menyentuh berkas.
func (l ArtifactLocator) Validate() error {
	if err := validateArtifactLocalPath(l.Path); err != nil {
		return err
	}
	if l.FormatOverride != "" {
		return l.FormatOverride.Validate()
	}
	return nil
}

// ArtifactInspection adalah hasil inspeksi satu artefak: bukti deteksi,
// manifest artefak, manifest tensor kanonik bila adapter storage dapat
// menyediakannya, kemampuan adapter yang sebenarnya, dan diagnostik
// non-fatal. Inspection bukan bukti assemblability atau eksekusi.
type ArtifactInspection struct {
	Detection      ArtifactDetection        `json:"detection"`
	Manifest       ArtifactManifest         `json:"manifest"`
	TensorManifest *CanonicalTensorManifest `json:"tensor_manifest,omitempty"`
	Capabilities   ArtifactCapabilities     `json:"capabilities"`
	Diagnostics    []ArtifactDiagnostic     `json:"diagnostics,omitempty"`
}

// Clone mengembalikan salinan bebas alias dari hasil inspeksi.
func (in ArtifactInspection) Clone() ArtifactInspection {
	result := in
	result.Detection = in.Detection.Clone()
	result.Manifest = in.Manifest.Clone()
	if in.TensorManifest != nil {
		copyValue := in.TensorManifest.Clone()
		result.TensorManifest = &copyValue
	}
	result.Diagnostics = append([]ArtifactDiagnostic(nil), in.Diagnostics...)
	return result
}

// ArtifactHandle adalah pegangan terbuka yang dimiliki pemanggil.
// Close harus idempotent dan melepaskan semua sumber daya; Inspection
// mengembalikan salinan sehingga pemanggil tidak dapat mengubah state
// internal handle.
type ArtifactHandle interface {
	Inspection() (ArtifactInspection, error)
	Close() error
}

// StorageArtifactHandle membuka akses tensor satu per nama. Tensor yang
// dikembalikan dimiliki pemanggil dan tetap sah setelah handle ditutup,
// kecuali adapter mendokumentasikan lain secara eksplisit.
type StorageArtifactHandle interface {
	ArtifactHandle
	ReadTensor(ctx context.Context, name string) (*tensor.Tensor, error)
}

// GraphArtifactHandle membuka akses graph yang telah diurai dan
// divalidasi untuk adapter graph (mis. ONNX). ReadGraph menerbitkan
// model owned yang baru per panggilan: pemanggil wajib menutupnya,
// dan handle Close tidak menyentuh model yang sudah diterbitkan.
type GraphArtifactHandle interface {
	ArtifactHandle
	ReadGraph(ctx context.Context) (*ONNXModel, error)
}

// ArtifactAdapter adalah kontrak lifecycle satu format: inspect dan open
// adalah operasi yang dapat dibatalkan lewat ctx pada batas yang aman,
// kegagalan open tidak boleh menyisakan handle, dan implementasi harus
// aman dipakai bersamaan oleh banyak goroutine. Kemampuan adapter
// dinyatakan apa adanya; readable tidak berarti assemblable/executable.
// Limits melaporkan budget sumber daya efektif adapter sehingga pemanggil
// dapat membedakan budget kontrak dari budget parser format.
type ArtifactAdapter interface {
	Format() ArtifactFormatID
	Kind() ArtifactKind
	VersionRange() ArtifactVersionRange
	Capabilities() ArtifactCapabilities
	Limits() ArtifactContractLimits
	Inspect(ctx context.Context, locator ArtifactLocator) (ArtifactInspection, error)
	Open(ctx context.Context, locator ArtifactLocator) (ArtifactHandle, error)
}

func validateArtifactAdapter(adapter ArtifactAdapter) error {
	if adapter == nil {
		return fmt.Errorf("%w: nil artifact adapter", errs.ErrInvalidArgument)
	}
	format := adapter.Format()
	if err := format.Validate(); err != nil {
		return err
	}
	kind, _ := format.Kind()
	if adapter.Kind() != kind {
		return fmt.Errorf("%w: artifact adapter for %s declares kind %q, want %q", errs.ErrInvalidArgument, format, adapter.Kind(), kind)
	}
	versionRange := adapter.VersionRange()
	if err := versionRange.Validate(); err != nil {
		return err
	}
	known, _ := ArtifactFormatVersionRange(format)
	if versionRange.Min < known.Min || versionRange.Max > known.Max {
		return fmt.Errorf("%w: artifact adapter for %s declares version range %d..%d outside known %d..%d", errs.ErrInvalidArgument, format, versionRange.Min, versionRange.Max, known.Min, known.Max)
	}
	limits := adapter.Limits()
	if err := limits.Validate(); err != nil {
		return fmt.Errorf("artifact adapter for %s: %w", format, err)
	}
	capabilities := adapter.Capabilities()
	if err := capabilities.Validate(); err != nil {
		return err
	}
	if capabilities.Decompresses && limits.MaxDecompressedBytes <= 0 {
		return fmt.Errorf("%w: artifact adapter for %s declares decompression without a positive decompressed-byte budget", errs.ErrInvalidArgument, format)
	}
	if !capabilities.Decompresses && limits.MaxDecompressedBytes != 0 {
		return fmt.Errorf("%w: artifact adapter for %s declares a decompressed-byte budget without decompression", errs.ErrInvalidArgument, format)
	}
	return nil
}

// ArtifactAdapterRegistry adalah registry instance (bukan state global)
// dari adapter format. Registrasi divalidasi sebelum lock, atomik
// terhadap tumpang-tindih rentang versi, dan pemilihan deterministik:
// dua adapter untuk format yang sama tidak boleh mengklaim rentang
// versi yang tumpang tindih, sehingga Lookup selalu menemukan paling
// banyak satu kandidat.
type ArtifactAdapterRegistry struct {
	mu       sync.RWMutex
	adapters map[ArtifactFormatID][]ArtifactAdapter
}

// NewArtifactAdapterRegistry membuat registry adapter kosong.
func NewArtifactAdapterRegistry() *ArtifactAdapterRegistry {
	return &ArtifactAdapterRegistry{adapters: make(map[ArtifactFormatID][]ArtifactAdapter)}
}

// Register menambahkan adapter secara atomik. Registrasi yang tumpang
// tindih dengan adapter yang sudah terdaftar ditolak tanpa mengubah
// registry.
func (r *ArtifactAdapterRegistry) Register(adapter ArtifactAdapter) error {
	if r == nil {
		return fmt.Errorf("%w: nil artifact adapter registry", errs.ErrInvalidState)
	}
	if err := validateArtifactAdapter(adapter); err != nil {
		return err
	}
	format := adapter.Format()
	candidate := adapter.VersionRange()
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.adapters == nil {
		r.adapters = make(map[ArtifactFormatID][]ArtifactAdapter)
	}
	for _, existing := range r.adapters[format] {
		other := existing.VersionRange()
		if candidate.Min <= other.Max && other.Min <= candidate.Max {
			return fmt.Errorf("%w: artifact adapter for %s version range %d..%d overlaps registered %d..%d", errs.ErrInvalidState, format, candidate.Min, candidate.Max, other.Min, other.Max)
		}
	}
	r.adapters[format] = append(r.adapters[format], adapter)
	return nil
}

// Lookup memilih adapter untuk format dan versi tertentu secara
// deterministik. Kegagalan dibedakan menjadi format yang belum
// terdaftar dan versi yang tidak dicakup adapter mana pun.
func (r *ArtifactAdapterRegistry) Lookup(format ArtifactFormatID, version int64) (ArtifactAdapter, error) {
	if r == nil {
		return nil, fmt.Errorf("%w: nil artifact adapter registry", errs.ErrInvalidState)
	}
	if err := format.Validate(); err != nil {
		return nil, err
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	candidates := append([]ArtifactAdapter(nil), r.adapters[format]...)
	matched := make([]ArtifactAdapter, 0, len(candidates))
	for _, candidate := range candidates {
		if candidate.VersionRange().Contains(version) {
			matched = append(matched, candidate)
		}
	}
	if len(matched) == 0 {
		if len(candidates) == 0 {
			return nil, newArtifactDiagnosticError(ArtifactDiagnosticNotRegistered, format, version, "no artifact adapter is registered for format %s", format)
		}
		return nil, newArtifactDiagnosticError(ArtifactDiagnosticUnsupportedVersion, format, version, "no registered artifact adapter for format %s covers version %d", format, version)
	}
	sort.Slice(matched, func(i, j int) bool {
		if matched[i].VersionRange().Min != matched[j].VersionRange().Min {
			return matched[i].VersionRange().Min < matched[j].VersionRange().Min
		}
		return matched[i].VersionRange().Max < matched[j].VersionRange().Max
	})
	return matched[0], nil
}

// LookupForDetection memilih adapter untuk hasil deteksi. Bila versi
// hasil deteksi nol (deklarasi override tanpa versi konten), adapter
// dipilih hanya bila tepat satu kandidat terdaftar untuk format itu;
// selain itu hasilnya ambigu secara eksplisit.
func (r *ArtifactAdapterRegistry) LookupForDetection(det ArtifactDetection) (ArtifactAdapter, error) {
	if r == nil {
		return nil, fmt.Errorf("%w: nil artifact adapter registry", errs.ErrInvalidState)
	}
	if det.Format == "" {
		if det.Diagnostic != nil {
			return nil, &ArtifactDiagnosticError{Diagnostic: *det.Diagnostic}
		}
		return nil, newArtifactDiagnosticError(ArtifactDiagnosticUnsupportedFormat, "", 0, "artifact detection did not identify a format")
	}
	if det.Version > 0 {
		return r.Lookup(det.Format, det.Version)
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	candidates := append([]ArtifactAdapter(nil), r.adapters[det.Format]...)
	if len(candidates) == 0 {
		return nil, newArtifactDiagnosticError(ArtifactDiagnosticNotRegistered, det.Format, 0, "no artifact adapter is registered for format %s", det.Format)
	}
	if len(candidates) > 1 {
		return nil, newArtifactDiagnosticError(ArtifactDiagnosticAmbiguousFormat, det.Format, 0, "artifact version is unknown and %d %s adapters are registered", len(candidates), det.Format)
	}
	return candidates[0], nil
}

// Adapters mengembalikan semua adapter terdaftar dalam urutan
// deterministik (format, lalu rentang versi).
func (r *ArtifactAdapterRegistry) Adapters() []ArtifactAdapter {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	result := make([]ArtifactAdapter, 0)
	for format, adapters := range r.adapters {
		_ = format
		result = append(result, adapters...)
	}
	sort.Slice(result, func(i, j int) bool {
		if result[i].Format() != result[j].Format() {
			return result[i].Format() < result[j].Format()
		}
		if result[i].VersionRange().Min != result[j].VersionRange().Min {
			return result[i].VersionRange().Min < result[j].VersionRange().Min
		}
		return result[i].VersionRange().Max < result[j].VersionRange().Max
	})
	return result
}

// Formats mengembalikan format yang memiliki adapter terdaftar, terurut.
func (r *ArtifactAdapterRegistry) Formats() []ArtifactFormatID {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	result := make([]ArtifactFormatID, 0, len(r.adapters))
	for format := range r.adapters {
		result = append(result, format)
	}
	sort.Slice(result, func(i, j int) bool { return result[i] < result[j] })
	return result
}

func verifyArtifactInspectionAgainstDetection(insp ArtifactInspection, det ArtifactDetection) error {
	if insp.Detection.Format == "" {
		return newArtifactDiagnosticError(ArtifactDiagnosticMalformed, det.Format, det.Version, "adapter inspection does not identify the opened artifact format")
	}
	if insp.Detection.Format != det.Format {
		return newArtifactDiagnosticError(ArtifactDiagnosticAmbiguousFormat, det.Format, det.Version, "adapter opened format %s but detection identified %s", insp.Detection.Format, det.Format)
	}
	if det.Version > 0 && insp.Detection.Version != 0 && insp.Detection.Version != det.Version {
		return newArtifactDiagnosticError(ArtifactDiagnosticAmbiguousFormat, det.Format, det.Version, "adapter opened version %d but detection identified version %d", insp.Detection.Version, det.Version)
	}
	return nil
}

// artifactAdapterReadContext menerapkan budget waktu baca efektif adapter
// sebagai deadline context. Budget ini kooperatif: adapter harus memeriksa
// ctx pada batas yang aman, dan batas waktu bukan sandbox preemptif.
func artifactAdapterReadContext(ctx context.Context, adapter ArtifactAdapter) (context.Context, context.CancelFunc, error) {
	limits := adapter.Limits()
	if err := limits.Validate(); err != nil {
		return nil, nil, fmt.Errorf("%w: artifact adapter for %s declares invalid read budget: %v", errs.ErrInvalidState, adapter.Format(), err)
	}
	opCtx, cancel := context.WithTimeout(ctx, limits.MaxReadTime)
	return opCtx, cancel, nil
}

// OpenArtifact mendeteksi format dari konten berkas, memilih adapter
// secara deterministik, lalu membuka handle dengan budget waktu baca
// adapter. Bila terjadi kesalahan setelah handle diperoleh dari adapter,
// handle tersebut ditutup dan tidak pernah diterbitkan kepada pemanggil.
func OpenArtifact(ctx context.Context, registry *ArtifactAdapterRegistry, locator ArtifactLocator, limits ArtifactContractLimits) (ArtifactHandle, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := locator.Validate(); err != nil {
		return nil, err
	}
	det, err := DetectArtifactFile(locator.Path, locator.FormatOverride, limits)
	if err != nil {
		return nil, err
	}
	adapter, err := registry.LookupForDetection(det)
	if err != nil {
		return nil, err
	}
	opCtx, cancel, err := artifactAdapterReadContext(ctx, adapter)
	if err != nil {
		return nil, err
	}
	defer cancel()
	handle, err := adapter.Open(opCtx, locator)
	if err != nil {
		return nil, err
	}
	if handle == nil {
		return nil, fmt.Errorf("%w: artifact adapter for %s returned a nil handle", errs.ErrInternal, det.Format)
	}
	if err := opCtx.Err(); err != nil {
		_ = handle.Close()
		return nil, err
	}
	insp, err := handle.Inspection()
	if err != nil {
		_ = handle.Close()
		return nil, err
	}
	if err := opCtx.Err(); err != nil {
		_ = handle.Close()
		return nil, err
	}
	if err := verifyArtifactInspectionAgainstDetection(insp, det); err != nil {
		_ = handle.Close()
		return nil, err
	}
	return handle, nil
}

// InspectArtifact mendeteksi dan menginspeksi artefak tanpa membuka
// handle yang dapat dibaca tensor/graph, dengan budget waktu baca adapter.
func InspectArtifact(ctx context.Context, registry *ArtifactAdapterRegistry, locator ArtifactLocator, limits ArtifactContractLimits) (ArtifactInspection, error) {
	if ctx == nil {
		return ArtifactInspection{}, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return ArtifactInspection{}, err
	}
	if err := locator.Validate(); err != nil {
		return ArtifactInspection{}, err
	}
	det, err := DetectArtifactFile(locator.Path, locator.FormatOverride, limits)
	if err != nil {
		return ArtifactInspection{}, err
	}
	adapter, err := registry.LookupForDetection(det)
	if err != nil {
		return ArtifactInspection{}, err
	}
	opCtx, cancel, err := artifactAdapterReadContext(ctx, adapter)
	if err != nil {
		return ArtifactInspection{}, err
	}
	defer cancel()
	insp, err := adapter.Inspect(opCtx, locator)
	if err != nil {
		return ArtifactInspection{}, err
	}
	if err := opCtx.Err(); err != nil {
		return ArtifactInspection{}, err
	}
	if err := verifyArtifactInspectionAgainstDetection(insp, det); err != nil {
		return ArtifactInspection{}, err
	}
	return insp.Clone(), nil
}
