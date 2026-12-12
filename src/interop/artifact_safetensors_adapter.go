package interop

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// SafetensorsArtifactAdapter adalah adapter kontrak TASK_38 pertama
// untuk format SafeTensors. Ia memakai ulang reader yang ada:
// pembacaan header bersama untuk Inspect dan
// ReadSafetensorsFile untuk Open. Mode pemuatannya eager-copy karena
// parser saat ini menyalin seluruh berkas; adapter ini tidak mengklaim
// lazy atau memory-mapped, dan tidak mengklaim assemblability model.
type SafetensorsArtifactAdapter struct {
	contract   ArtifactContractLimits
	fileLimits SafetensorsLimits
}

// NewSafetensorsArtifactAdapter membuat adapter dengan batas deteksi/
// manifest dan batas parser berkas yang eksplisit. Budget efektif adapter
// adalah irisan (nilai minimum) budget kontrak dan budget parser untuk
// setiap dimensi yang dimiliki parser; Limits melaporkan irisan itu.
func NewSafetensorsArtifactAdapter(contractLimits ArtifactContractLimits, fileLimits SafetensorsLimits) (*SafetensorsArtifactAdapter, error) {
	if err := contractLimits.Validate(); err != nil {
		return nil, err
	}
	if err := fileLimits.Validate(); err != nil {
		return nil, err
	}
	if contractLimits.MaxDecompressedBytes != 0 {
		return nil, fmt.Errorf("%w: safetensors artifact adapter does not decompress; decompressed-byte budget must be zero", errs.ErrInvalidArgument)
	}
	effective := contractLimits
	effective.MaxHeaderBytes = minArtifactInt64(effective.MaxHeaderBytes, fileLimits.MaxHeaderBytes)
	effective.MaxTensors = min(effective.MaxTensors, fileLimits.MaxTensors)
	effective.MaxRank = min(effective.MaxRank, fileLimits.MaxShapeRank)
	effective.MaxDimension = minArtifactInt64(effective.MaxDimension, fileLimits.MaxDimension)
	effective.MaxElements = minArtifactInt64(effective.MaxElements, fileLimits.MaxElements)
	effective.MaxStringBytes = min(effective.MaxStringBytes, fileLimits.MaxStringBytes)
	effective.MaxMetadataBytes = minArtifactInt64(effective.MaxMetadataBytes, fileLimits.MaxMetadataBytes)
	effective.MaxTotalBytes = minArtifactInt64(effective.MaxTotalBytes, fileLimits.MaxFileBytes)
	// Parser yang disimpan adalah interseksinya dengan budget efektif,
	// sehingga Limits() yang dilaporkan adapter benar-benar ditegakkan
	// jalur baca langsung (Inspect/Open), bukan hanya pada laporan.
	parserLimits := fileLimits
	parserLimits.MaxFileBytes = effective.MaxTotalBytes
	parserLimits.MaxHeaderBytes = effective.MaxHeaderBytes
	parserLimits.MaxTensors = effective.MaxTensors
	parserLimits.MaxShapeRank = effective.MaxRank
	parserLimits.MaxDimension = effective.MaxDimension
	parserLimits.MaxElements = effective.MaxElements
	parserLimits.MaxStringBytes = effective.MaxStringBytes
	parserLimits.MaxMetadataBytes = effective.MaxMetadataBytes
	return &SafetensorsArtifactAdapter{contract: effective, fileLimits: parserLimits}, nil
}

func minArtifactInt64(a, b int64) int64 {
	if a < b {
		return a
	}
	return b
}

// NewDefaultSafetensorsArtifactAdapter membuat adapter dengan batas default.
func NewDefaultSafetensorsArtifactAdapter() (*SafetensorsArtifactAdapter, error) {
	return NewSafetensorsArtifactAdapter(DefaultArtifactContractLimits(), DefaultSafetensorsLimits())
}

// Format mengembalikan format adapter.
func (a *SafetensorsArtifactAdapter) Format() ArtifactFormatID { return ArtifactFormatSafetensors }

// Kind mengembalikan jenis taksonomi adapter.
func (a *SafetensorsArtifactAdapter) Kind() ArtifactKind { return ArtifactKindStorage }

// VersionRange mengembalikan rentang versi SafeTensors yang diterima.
func (a *SafetensorsArtifactAdapter) VersionRange() ArtifactVersionRange {
	return ArtifactVersionRange{Min: 1, Max: 1}
}

// Capabilities melaporkan kemampuan sebenarnya jalur SafeTensors saat
// ini: artefak dan tensor dapat dibaca, perakitan model adalah
// kemampuan builder terpisah, dan tidak ada eksekusi di adapter ini.
func (a *SafetensorsArtifactAdapter) Capabilities() ArtifactCapabilities {
	return ArtifactCapabilities{
		ArtifactReadable: true,
		TensorReadable:   true,
		LoadingMode:      ArtifactLoadingEager,
	}
}

// Limits melaporkan budget efektif adapter ini. Nilai-nilai ini sudah
// diverifikasi tidak melampaui budget parser SafeTensors saat konstruksi.
func (a *SafetensorsArtifactAdapter) Limits() ArtifactContractLimits { return a.contract }

// AdapterStatus melaporkan status kompatibilitas adapter SafeTensors
// beserta bukti lokalnya. Status tetap experimental karena matriks
// format tidak mengklaim parity terhadap checkpoint eksternal.
func (a *SafetensorsArtifactAdapter) AdapterStatus() ArtifactAdapterStatus {
	return declaredArtifactAdapterStatus(a, StatusExperimental, []string{
		"docs/public/guides/MODEL_INTEROP.md#universal-artifact-contract-task_38",
		"src/interop/artifact_adapter_test.go:TestSafetensorsArtifactAdapterOpenReadAndLifecycle",
		"src/interop/artifact_conformance_test.go:TestArtifactAdapterConformance",
	})
}

func safetensorsInspectionID(base string, size int64, tensorCount int) string {
	candidate := "safetensors:" + base
	if err := validateArtifactIdentifier(candidate, DefaultArtifactContractLimits().MaxStringBytes, "artifact_id"); err == nil {
		return candidate
	}
	return fmt.Sprintf("safetensors:unnamed-%d-bytes-%d-tensors", size, tensorCount)
}

// safetensorsEntriesToCanonicalTensors mengubah entri header yang
// sudah tervalidasi menjadi metadata tensor kanonik terurut nama dengan
// offset byte absolut di dalam berkas (prefix 8 byte + header + payload).
func safetensorsEntriesToCanonicalTensors(entries []safetensorsOffset, base string, headerLen int64) []CanonicalTensor {
	ordered := append([]safetensorsOffset(nil), entries...)
	sort.Slice(ordered, func(i, j int) bool { return ordered[i].name < ordered[j].name })
	tensors := make([]CanonicalTensor, 0, len(ordered))
	for _, entry := range ordered {
		tensors = append(tensors, CanonicalTensor{
			Name:            entry.name,
			Shape:           append([]int64(nil), entry.entry.Shape.Dims()...),
			DType:           entry.entry.DType.String(),
			Layout:          "contiguous",
			ByteOrder:       "little",
			StorageEncoding: "raw",
			File:            base,
			ByteOffset:      8 + headerLen + entry.begin,
			ByteSize:        entry.end - entry.begin,
		})
	}
	return tensors
}

func buildSafetensorsInspection(entries []safetensorsOffset, base string, fileSize int64, headerLen int64, contract ArtifactContractLimits, capabilities ArtifactCapabilities) (ArtifactInspection, error) {
	fileEntry := ArtifactFile{Name: base, Role: ArtifactFileRoleWeights, SizeBytes: fileSize}
	if err := fileEntry.Validate(contract); err != nil {
		return ArtifactInspection{}, err
	}
	id := safetensorsInspectionID(base, fileSize, len(entries))
	tensors := safetensorsEntriesToCanonicalTensors(entries, base, headerLen)
	manifest := ArtifactManifest{
		SchemaVersion: ArtifactSchemaVersion,
		ArtifactID:    id,
		Kind:          ArtifactKindStorage,
		Format:        ArtifactFormatSafetensors,
		FormatVersion: "1",
		Files:         []ArtifactFile{fileEntry},
	}
	if err := manifest.Validate(contract); err != nil {
		return ArtifactInspection{}, err
	}
	tensorManifest := CanonicalTensorManifest{
		SchemaVersion: CanonicalTensorManifestSchemaVersion,
		ArtifactID:    id,
		Format:        ArtifactFormatSafetensors,
		FormatVersion: "1",
		Files:         []ArtifactFile{fileEntry},
		Tensors:       tensors,
	}
	if err := tensorManifest.Validate(contract); err != nil {
		return ArtifactInspection{}, err
	}
	return ArtifactInspection{
		Detection: ArtifactDetection{
			Kind:     ArtifactKindStorage,
			Format:   ArtifactFormatSafetensors,
			Version:  1,
			Evidence: ArtifactEvidenceContent,
			Size:     fileSize,
		},
		Manifest:       manifest,
		TensorManifest: &tensorManifest,
		Capabilities:   capabilities,
	}, nil
}

func (a *SafetensorsArtifactAdapter) validateLocator(locator ArtifactLocator) error {
	if err := locator.Validate(); err != nil {
		return err
	}
	if locator.FormatOverride != "" && locator.FormatOverride != ArtifactFormatSafetensors {
		return newArtifactDiagnosticError(ArtifactDiagnosticAmbiguousFormat, locator.FormatOverride, 0, "locator override %s does not match safetensors adapter format", locator.FormatOverride)
	}
	return nil
}

// Inspect memvalidasi struktur header dan rentang offset SafeTensors
// dari berkas tanpa membaca payload tensor.
func (a *SafetensorsArtifactAdapter) Inspect(ctx context.Context, locator ArtifactLocator) (ArtifactInspection, error) {
	if ctx == nil {
		return ArtifactInspection{}, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return ArtifactInspection{}, err
	}
	if err := a.validateLocator(locator); err != nil {
		return ArtifactInspection{}, err
	}
	headerFile, err := readSafetensorsHeaderFile(locator.Path, a.fileLimits)
	if err != nil {
		if errors.Is(err, errs.ErrInvalidSerialization) {
			return ArtifactInspection{}, newArtifactDiagnosticError(ArtifactDiagnosticMalformed, ArtifactFormatSafetensors, 1, "safetensors header or data offsets are invalid")
		}
		return ArtifactInspection{}, err
	}
	if err := ctx.Err(); err != nil {
		return ArtifactInspection{}, err
	}
	return buildSafetensorsInspection(headerFile.entries, filepath.Base(locator.Path), headerFile.fileSize, headerFile.headerLen, a.contract, a.Capabilities())
}

// Open menginspeksi struktur lalu memuat berkas secara eager dengan
// reader yang ada. Pembacaan penuh tidak dapat dibatalkan di tengah
// jalan; ctx diperiksa sebelum inspeksi, sebelum pemuatan, dan sesudah
// pemuatan selesai pada batas aman.
func (a *SafetensorsArtifactAdapter) Open(ctx context.Context, locator ArtifactLocator) (ArtifactHandle, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if _, err := a.Inspect(ctx, locator); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	beforeInfo, err := os.Stat(locator.Path)
	if err != nil {
		return nil, artifactStatError("stat safetensors artifact", err)
	}
	file, err := ReadSafetensorsFile(locator.Path, a.fileLimits)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	entries := make([]safetensorsOffset, 0, len(file.Names()))
	for _, name := range file.Names() {
		meta, ok := file.Metadata(name)
		if !ok {
			return nil, fmt.Errorf("%w: safetensors tensor %q disappeared while opening", errs.ErrInvalidState, name)
		}
		offset := file.offsets[name]
		entries = append(entries, safetensorsOffset{name: name, entry: meta, begin: offset[0], end: offset[1]})
	}
	var maxEnd int64
	for _, entry := range entries {
		if entry.end > maxEnd {
			maxEnd = entry.end
		}
	}
	afterInfo, err := os.Stat(locator.Path)
	if err != nil {
		return nil, artifactStatError("stat safetensors artifact", err)
	}
	if afterInfo.Size() != beforeInfo.Size() {
		return nil, fmt.Errorf("%w: safetensors artifact changed size while opening", errs.ErrInvalidState)
	}
	headerLen := beforeInfo.Size() - 8 - int64(len(file.data))
	if headerLen < 0 || maxEnd != int64(len(file.data)) {
		return nil, fmt.Errorf("%w: safetensors artifact changed size while opening", errs.ErrInvalidState)
	}
	inspection, err := buildSafetensorsInspection(entries, filepath.Base(locator.Path), beforeInfo.Size(), headerLen, a.contract, a.Capabilities())
	if err != nil {
		return nil, err
	}
	return &safetensorsArtifactHandle{inspection: inspection, file: file}, nil
}

type safetensorsArtifactHandle struct {
	mu         sync.Mutex
	inspection ArtifactInspection
	file       *SafetensorsFile
	closed     bool
}

// Inspection mengembalikan salinan inspeksi; handle yang sudah ditutup
// mengembalikan ErrInvalidState.
func (h *safetensorsArtifactHandle) Inspection() (ArtifactInspection, error) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		return ArtifactInspection{}, fmt.Errorf("%w: safetensors artifact handle is closed", errs.ErrInvalidState)
	}
	return h.inspection.Clone(), nil
}

// ReadTensor mendekode satu tensor bernama menjadi tensor yang dimiliki
// pemanggil. Pembacaan konkuren aman; Close bersifat idempotent.
func (h *safetensorsArtifactHandle) ReadTensor(ctx context.Context, name string) (*tensor.Tensor, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		return nil, fmt.Errorf("%w: safetensors artifact handle is closed", errs.ErrInvalidState)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if _, ok := h.file.Metadata(name); !ok {
		return nil, fmt.Errorf("%w: safetensors tensor %q", errs.ErrMissingWeights, name)
	}
	return h.file.Tensor(name)
}

// Close menutup handle secara idempotent dan melepas referensi data.
func (h *safetensorsArtifactHandle) Close() error {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.closed = true
	h.file = nil
	return nil
}
