package interop

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// SafetensorsArtifactAdapter adalah adapter kontrak TASK_38 untuk
// format SafeTensors, diperluas TASK_39 T39.1/T39.4:
//
//   - Locator berkas tunggal: perilaku TASK_38 yang sama, tetapi
//     payload kini dibaca malas per tensor (ReadAt pada rentang
//     tensor) alih-alih menyalin seluruh berkas saat Open.
//   - Locator direktori checkpoint atau berkas
//     safetensors.index.json: resolusi didelegasikan ke
//     ResolveCheckpointIndex TASK_32 (indeks otoritatif: himpunan
//     nama per shard harus sama persis dengan indeks, duplikat dan
//     tata letak ambigu ditolak) — adapter ini tidak menulis resolver
//     kedua. Shard dibuka sebagai sumber berkas yang dipertahankan
//     handle; tensor dibaca per rentang dari shard pemiliknya.
//
// Mode pemuatannya on-demand yang jujur: Open hanya memvalidasi
// header/indeks dan membuka berkas, tanpa materialisasi payload.
// Berkas sumber tidak boleh dimutasi selama handle terbuka (ukuran
// diverifikasi ulang saat Open; mutasi seukuran tidak dapat
// dideteksi format SafeTensors). ReadTensor mengembalikan tensor
// owned pemanggil yang tetap sah setelah handle ditutup.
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
	// MaxTotalBytes kontrak adalah budget TOTAL seluruh berkas
	// (semua shard); MaxFileBytes parser adalah budget PER berkas.
	// Keduanya tidak boleh di-clamp satu sama lain: meng-clamp total
	// ke batas per-file menolak checkpoint sharded sah yang
	// totalnya melebihi satu berkas (regresi D1-2).
	parserLimits := fileLimits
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

// Capabilities melaporkan kemampuan sebenarnya jalur SafeTensors:
// artefak dan tensor dapat dibaca secara on-demand per rentang,
// perakitan model adalah kemampuan builder terpisah, dan tidak ada
// eksekusi di adapter ini.
func (a *SafetensorsArtifactAdapter) Capabilities() ArtifactCapabilities {
	return ArtifactCapabilities{
		ArtifactReadable: true,
		TensorReadable:   true,
		LoadingMode:      ArtifactLoadingOnDemand,
	}
}

// Limits melaporkan budget efektif adapter ini. Nilai-nilai ini sudah
// diverifikasi tidak melampaui budget parser SafeTensors saat konstruksi.
func (a *SafetensorsArtifactAdapter) Limits() ArtifactContractLimits { return a.contract }

// AdapterStatus melaporkan status kompatibilitas adapter SafeTensors
// beserta bukti lokalnya.
func (a *SafetensorsArtifactAdapter) AdapterStatus() ArtifactAdapterStatus {
	return declaredArtifactAdapterStatus(a, StatusExperimental, []string{
		"src/interop/artifact_adapter_test.go:TestSafetensorsArtifactAdapterOpenReadAndLifecycle",
		"src/interop/artifact_conformance_test.go:TestArtifactAdapterConformance",
		"src/interop/artifact_safetensors_sharded_test.go:TestSafetensorsArtifactAdapterShardedDirectoryLifecycle",
		"src/interop/artifact_safetensors_quantization_test.go:TestSafetensorsAdapterAttachesQuantizationFromSiblingConfig",
		"docs/public/guides/MODEL_INTEROP.md#universal-artifact-contract-task_38",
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

// safetensorsLocatorLayout mengklasifikasikan locator: direktori
// checkpoint atau berkas indeks berarti tata letak TASK_32; berkas
// .safetensors biasa berarti satu berkas. Direktori yang bukan
// checkpoint ditangani resolver TASK_32 sebagai missing weights.
func safetensorsLocatorLayout(path string) (dir string, sharded bool, err error) {
	info, err := os.Stat(path)
	if err != nil {
		return "", false, artifactStatError("stat safetensors artifact", err)
	}
	if info.IsDir() {
		return path, true, nil
	}
	if !info.Mode().IsRegular() {
		return "", false, fmt.Errorf("%w: artifact path is not a regular file", errs.ErrInvalidArgument)
	}
	if filepath.Base(path) == SafetensorsIndexFileName {
		return filepath.Dir(path), true, nil
	}
	return "", false, nil
}

// Inspect memvalidasi struktur header/indeks SafeTensors tanpa membaca
// payload tensor. Untuk locator direktori/indeks, resolusi memakai
// ResolveCheckpointIndex TASK_32 apa adanya.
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
	dir, sharded, err := safetensorsLocatorLayout(locator.Path)
	if err != nil {
		return ArtifactInspection{}, err
	}
	if sharded {
		resolution, err := a.resolveSharded(ctx, dir)
		if err != nil {
			return ArtifactInspection{}, err
		}
		return a.buildShardedInspection(resolution)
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
	inspection, err := buildSafetensorsInspection(headerFile.entries, filepath.Base(locator.Path), headerFile.fileSize, headerFile.headerLen, a.contract, a.Capabilities())
	if err != nil {
		return ArtifactInspection{}, err
	}
	if err := a.attachSafetensorsQuantization(ctx, &inspection, filepath.Dir(locator.Path)); err != nil {
		return ArtifactInspection{}, err
	}
	return inspection, nil
}

// Open memvalidasi header/indeks lalu membuka berkas sumber yang
// dipertahankan handle. Payload tensor hanya dibaca (per rentang)
// saat ReadTensor dipanggil; kegagalan saat membuka berkas sumber
// menutup semua berkas yang sudah dibuka dan tidak menerbitkan handle.
func (a *SafetensorsArtifactAdapter) Open(ctx context.Context, locator ArtifactLocator) (ArtifactHandle, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := a.validateLocator(locator); err != nil {
		return nil, err
	}
	dir, sharded, err := safetensorsLocatorLayout(locator.Path)
	if err != nil {
		return nil, err
	}
	if sharded {
		return a.openSharded(ctx, dir)
	}
	headerFile, err := readSafetensorsHeaderFile(locator.Path, a.fileLimits)
	if err != nil {
		if errors.Is(err, errs.ErrInvalidSerialization) {
			return nil, newArtifactDiagnosticError(ArtifactDiagnosticMalformed, ArtifactFormatSafetensors, 1, "safetensors header or data offsets are invalid")
		}
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	base := filepath.Base(locator.Path)
	file, err := os.Open(locator.Path)
	if err != nil {
		return nil, artifactStatError("open safetensors artifact", err)
	}
	info, err := file.Stat()
	if err != nil || info.Size() != headerFile.fileSize {
		_ = file.Close()
		return nil, fmt.Errorf("%w: safetensors artifact changed size while opening", errs.ErrInvalidState)
	}
	inspection, err := buildSafetensorsInspection(headerFile.entries, base, headerFile.fileSize, headerFile.headerLen, a.contract, a.Capabilities())
	if err != nil {
		_ = file.Close()
		return nil, err
	}
	if err := a.attachSafetensorsQuantization(ctx, &inspection, filepath.Dir(locator.Path)); err != nil {
		_ = file.Close()
		return nil, err
	}
	locations := make(map[string]safetensorsTensorLocation, len(headerFile.entries))
	for _, entry := range headerFile.entries {
		locations[entry.name] = safetensorsTensorLocation{
			shard: base, entry: entry.entry,
			offset: 8 + headerFile.headerLen + entry.begin, size: entry.end - entry.begin,
		}
	}
	return &safetensorsArtifactHandle{
		inspection: inspection,
		shards:     map[string]*safetensorsShardSource{base: {file: file, size: headerFile.fileSize}},
		tensors:    locations,
	}, nil
}
