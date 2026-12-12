package interop

import (
	"archive/zip"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// NPZArtifactAdapter adalah adapter storage TASK_39 T39.2 untuk arsip
// NPZ: zip berisi tepat entri .npy polos (satu per array, tanpa
// direktori/subdir dan tanpa berkas lain). Dekompresi dibatasi budget
// MaxDecompressedBytes kontrak; ukuran terkompresi berkas dibatasi
// MaxTotalBytes. CRC zip diverifikasi saat entri dibaca penuh di
// ReadTensor. Nama tensor adalah nama entri tanpa sufiks .npy.
type NPZArtifactAdapter struct {
	contract ArtifactContractLimits
}

// NewNPZArtifactAdapter membuat adapter NPZ dengan budget kontrak
// eksplisit; budget dekompresi positif wajib dinyatakan.
func NewNPZArtifactAdapter(contractLimits ArtifactContractLimits) (*NPZArtifactAdapter, error) {
	if err := contractLimits.Validate(); err != nil {
		return nil, err
	}
	if contractLimits.MaxDecompressedBytes <= 0 {
		return nil, fmt.Errorf("%w: npz artifact adapter requires a positive decompressed-byte budget", errs.ErrInvalidArgument)
	}
	return &NPZArtifactAdapter{contract: contractLimits}, nil
}

// NewDefaultNPZArtifactAdapter membuat adapter NPZ dengan batas default
// plus budget dekompresi default eksplisit (total kontrak).
func NewDefaultNPZArtifactAdapter() (*NPZArtifactAdapter, error) {
	limits := DefaultArtifactContractLimits()
	limits.MaxDecompressedBytes = limits.MaxTotalBytes
	return NewNPZArtifactAdapter(limits)
}

// Format mengembalikan format adapter.
func (a *NPZArtifactAdapter) Format() ArtifactFormatID { return ArtifactFormatNPZ }

// Kind mengembalikan jenis taksonomi adapter.
func (a *NPZArtifactAdapter) Kind() ArtifactKind { return ArtifactKindStorage }

// VersionRange mengembalikan versi kontrak kontainer NPZ.
func (a *NPZArtifactAdapter) VersionRange() ArtifactVersionRange {
	return ArtifactVersionRange{Min: 1, Max: 1}
}

// Capabilities melaporkan kemampuan sebenarnya adapter NPZ.
func (a *NPZArtifactAdapter) Capabilities() ArtifactCapabilities {
	return ArtifactCapabilities{
		ArtifactReadable: true,
		TensorReadable:   true,
		Decompresses:     true,
		LoadingMode:      ArtifactLoadingOnDemand,
	}
}

// Limits melaporkan budget efektif adapter ini.
func (a *NPZArtifactAdapter) Limits() ArtifactContractLimits { return a.contract }

// AdapterStatus melaporkan status kompatibilitas adapter NPZ.
func (a *NPZArtifactAdapter) AdapterStatus() ArtifactAdapterStatus {
	return declaredArtifactAdapterStatus(a, StatusExperimental, []string{
		"src/interop/artifact_conformance_test.go:TestArtifactAdapterConformance",
		"src/interop/artifact_npy_test.go:TestNPZAdapterInspectOpenReadAndLifecycle",
		"src/interop/npy.go:readNPYHeader",
	})
}

type npzEntry struct {
	name    string
	file    *zip.File
	parsed  parsedNPYHeader
	uncompr int64
}

type npzParsed struct {
	inspection ArtifactInspection
	entries    map[string]*npzEntry
	file       *os.File
	size       int64
}

func (a *NPZArtifactAdapter) parseNPZ(ctx context.Context, locator ArtifactLocator) (*npzParsed, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := validateArtifactAdapterLocator(locator, ArtifactFormatNPZ); err != nil {
		return nil, err
	}
	info, err := os.Stat(locator.Path)
	if err != nil {
		return nil, artifactStatError("stat NPZ artifact", err)
	}
	if info.IsDir() {
		return nil, fmt.Errorf("%w: artifact path is a directory", errs.ErrInvalidArgument)
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("%w: artifact path is not a regular file", errs.ErrInvalidArgument)
	}
	if info.Size() > a.contract.MaxTotalBytes {
		return nil, &ResourceLimitError{Limit: "npz_file_bytes", Actual: info.Size(), Allowed: a.contract.MaxTotalBytes}
	}
	file, err := os.Open(locator.Path)
	if err != nil {
		return nil, artifactStatError("open NPZ artifact", err)
	}
	fail := func(err error) (*npzParsed, error) {
		_ = file.Close()
		return nil, err
	}
	// Pra-periksa jumlah entri dari End of Central Directory sebelum
	// zip.NewReader mematerialisasi seluruh direktori: arsip dengan
	// jumlah entri raksasa memaksa alokasi slice zip.File besar
	// sebelum batas MaxTensors sempat ditegakkan. Bila EOCD tidak
	// terbaca meyakinkan, pemeriksaan lama sesudah NewReader tetap
	// menjadi gerbangnya.
	if declared, known := npzDeclaredEntryCount(file, info.Size()); known && declared > int64(a.contract.MaxTensors) {
		return fail(&ResourceLimitError{Limit: "npz_entries", Actual: declared, Allowed: int64(a.contract.MaxTensors)})
	}
	reader, err := zip.NewReader(file, info.Size())
	if err != nil {
		return fail(artifactAdapterParserError(ArtifactFormatNPZ, 1, fmt.Errorf("%w: invalid zip archive", errs.ErrInvalidSerialization)))
	}
	if len(reader.File) == 0 {
		return fail(artifactAdapterParserError(ArtifactFormatNPZ, 1, fmt.Errorf("%w: NPZ archive is empty", errs.ErrInvalidSerialization)))
	}
	if len(reader.File) > a.contract.MaxTensors {
		return fail(&ResourceLimitError{Limit: "npz_entries", Actual: int64(len(reader.File)), Allowed: int64(a.contract.MaxTensors)})
	}
	entries := make(map[string]*npzEntry, len(reader.File))
	var totalUncompressed int64
	for _, entryFile := range reader.File {
		if err := ctx.Err(); err != nil {
			return fail(err)
		}
		name, err := npzEntryTensorName(entryFile.Name)
		if err != nil {
			return fail(err)
		}
		if _, dup := entries[name]; dup {
			return fail(fmt.Errorf("%w: duplicate NPZ tensor %q", errs.ErrInvalidSerialization, name))
		}
		if entryFile.Method != zip.Store && entryFile.Method != zip.Deflate {
			return fail(fmt.Errorf("%w: NPZ entry %q uses unsupported compression method %d", errs.ErrUnsupportedOperation, name, entryFile.Method))
		}
		entrySize := int64(entryFile.UncompressedSize64)
		if entrySize < 0 {
			return fail(fmt.Errorf("%w: NPZ entry %q size overflows", errs.ErrInvalidSerialization, name))
		}
		next, err := checkedArtifactAdd(totalUncompressed, entrySize)
		if err != nil {
			return fail(err)
		}
		totalUncompressed = next
		if totalUncompressed > a.contract.MaxDecompressedBytes {
			return fail(&ResourceLimitError{Limit: "npz_decompressed_bytes", Actual: totalUncompressed, Allowed: a.contract.MaxDecompressedBytes})
		}
		rc, err := entryFile.Open()
		if err != nil {
			return fail(artifactAdapterParserError(ArtifactFormatNPZ, 1, fmt.Errorf("%w: NPZ entry cannot be opened", errs.ErrInvalidSerialization)))
		}
		parsed, err := readNPYHeader(rc, a.contract, entrySize)
		if err == nil {
			// Panjang stream aktual sesudah header wajib sama
			// dengan sisa deklarasi central directory: deklarasi
			// yang berbohong terhadap stream terpotong/lebih
			// panjang ditolak di Inspect/Open, bukan baru gagal
			// belakangan di ReadTensor (regresi D1-5). Membaca
			// sampai EOF memicu verifikasi CRC zip; mismatch CRC
			// tetap ditunda ke ReadTensor sesuai desain, jadi
			// ErrChecksum dengan panjang cocok diabaikan di sini.
			expectedRemaining := entrySize - parsed.DataOffset
			n, copyErr := io.Copy(io.Discard, &io.LimitedReader{R: rc, N: expectedRemaining + 1})
			if n != expectedRemaining {
				_ = rc.Close()
				return fail(artifactAdapterParserError(ArtifactFormatNPZ, 1, fmt.Errorf("%w: NPZ entry %q stream length does not match declared size", errs.ErrInvalidSerialization, name)))
			}
			if copyErr != nil && !errors.Is(copyErr, zip.ErrChecksum) {
				_ = rc.Close()
				return fail(artifactAdapterParserError(ArtifactFormatNPZ, 1, copyErr))
			}
		}
		_ = rc.Close()
		if err != nil {
			if errors.Is(err, context.Canceled) || IsResourceLimit(err) {
				return fail(err)
			}
			return fail(artifactAdapterParserError(ArtifactFormatNPZ, 1, err))
		}
		entries[name] = &npzEntry{name: name, file: entryFile, parsed: parsed, uncompr: entrySize}
	}
	if err := ctx.Err(); err != nil {
		return fail(err)
	}
	names := make([]string, 0, len(entries))
	for name := range entries {
		names = append(names, name)
	}
	sort.Strings(names)
	base := filepath.Base(locator.Path)
	tensors := make([]CanonicalTensor, 0, len(names))
	var virtualOffset int64
	for _, name := range names {
		entry := entries[name]
		tensors = append(tensors, npyCanonicalTensor(entry.parsed, name, base, virtualOffset, entry.uncompr, "zip-entry"))
		virtualOffset += entry.uncompr
	}
	tensorManifest := &CanonicalTensorManifest{
		SchemaVersion: CanonicalTensorManifestSchemaVersion,
		ArtifactID:    artifactSingleFileInspectionID(ArtifactFormatNPZ, base, info.Size(), len(tensors)),
		Format:        ArtifactFormatNPZ,
		FormatVersion: "1",
		Files:         []ArtifactFile{{Name: base, Role: ArtifactFileRoleWeights, SizeBytes: info.Size()}},
		Tensors:       tensors,
	}
	inspection, err := buildArtifactSingleFileInspection(
		ArtifactFormatNPZ, ArtifactKindStorage, 1, ArtifactEvidenceContent,
		base, info.Size(), ArtifactFileRoleWeights, len(tensors), tensorManifest, a.contract, a.Capabilities(),
	)
	if err != nil {
		_ = file.Close()
		return nil, err
	}
	return &npzParsed{inspection: inspection, entries: entries, file: file, size: info.Size()}, nil
}

func npzEntryTensorName(entryName string) (string, error) {
	if entryName == "" || strings.ContainsAny(entryName, `/\`) || strings.HasSuffix(entryName, "/") {
		return "", fmt.Errorf("%w: NPZ entry %q must be a plain .npy file name", errs.ErrInvalidArgument, entryName)
	}
	if !strings.HasSuffix(entryName, ".npy") {
		return "", fmt.Errorf("%w: NPZ entry %q is not a .npy array entry", errs.ErrUnsupportedOperation, entryName)
	}
	name := strings.TrimSuffix(entryName, ".npy")
	if name == "" || name == "." || name == ".." {
		return "", fmt.Errorf("%w: NPZ entry %q does not yield a tensor name", errs.ErrInvalidArgument, entryName)
	}
	if err := validateSafetensorsIndexWeightName(name, SafetensorsIndexLimits{MaxStringBytes: DefaultArtifactContractLimits().MaxStringBytes}); err != nil {
		return "", err
	}
	return name, nil
}

// Inspect memvalidasi arsip dan setiap header NPY entri (terbatas
// budget dekompresi) tanpa mendekompresi payload array penuh.
func (a *NPZArtifactAdapter) Inspect(ctx context.Context, locator ArtifactLocator) (ArtifactInspection, error) {
	parsed, err := a.parseNPZ(ctx, locator)
	if err != nil {
		return ArtifactInspection{}, err
	}
	_ = parsed.file.Close()
	return parsed.inspection, nil
}

// Open memvalidasi arsip + header lalu mempertahankan berkas untuk
// pembacaan entri per permintaan. Kegagalan menutup berkas dan tidak
// menerbitkan handle parsial.
func (a *NPZArtifactAdapter) Open(ctx context.Context, locator ArtifactLocator) (ArtifactHandle, error) {
	parsed, err := a.parseNPZ(ctx, locator)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		_ = parsed.file.Close()
		return nil, err
	}
	return &npzArtifactHandle{inspection: parsed.inspection, file: parsed.file, entries: parsed.entries}, nil
}

type npzArtifactHandle struct {
	mu         sync.RWMutex
	inspection ArtifactInspection
	file       *os.File
	entries    map[string]*npzEntry
	closed     bool
}

// Inspection mengembalikan salinan inspeksi handle.
func (h *npzArtifactHandle) Inspection() (ArtifactInspection, error) {
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed {
		return ArtifactInspection{}, fmt.Errorf("%w: NPZ artifact handle is closed", errs.ErrInvalidState)
	}
	return h.inspection.Clone(), nil
}

// ReadTensor mendekompresi tepat satu entri .npy (CRC zip diverifikasi
// pembaca saat EOF) dan mengembalikan tensor owned pemanggil.
func (h *npzArtifactHandle) ReadTensor(ctx context.Context, name string) (*tensor.Tensor, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed {
		return nil, fmt.Errorf("%w: NPZ artifact handle is closed", errs.ErrInvalidState)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	entry, ok := h.entries[name]
	if !ok {
		return nil, fmt.Errorf("%w: NPZ tensor %q", errs.ErrMissingWeights, name)
	}
	rc, err := entry.file.Open()
	if err != nil {
		return nil, fmt.Errorf("%w: NPZ entry cannot be opened", errs.ErrInvalidSerialization)
	}
	// contextReader memeriksa ctx sebelum setiap potongan yang dibaca
	// decompressor, sehingga cancel di tengah dekompresi entry besar
	// berhenti pada potongan berikutnya, bukan sesudah seluruh entri
	// terdekompresi dan teralokasi.
	data, readErr := io.ReadAll(io.LimitReader(&contextReader{ctx: ctx, r: rc}, entry.uncompr+1))
	closeErr := rc.Close()
	if readErr != nil {
		if errors.Is(readErr, context.Canceled) || errors.Is(readErr, context.DeadlineExceeded) {
			return nil, readErr
		}
		return nil, fmt.Errorf("%w: NPZ entry decompression failed", errs.ErrInvalidSerialization)
	}
	if closeErr != nil {
		return nil, fmt.Errorf("%w: NPZ entry close failed", errs.ErrInvalidSerialization)
	}
	if int64(len(data)) != entry.uncompr {
		return nil, fmt.Errorf("%w: NPZ entry size does not match its declared uncompressed size", errs.ErrInvalidSerialization)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	payload := data[entry.parsed.DataOffset:]
	return decodeTypedPayload(entry.parsed.DType, entry.parsed.ByteOrder, entry.parsed.Shape, payload, entry.parsed.Fortran)
}

// npzDeclaredEntryCount membaca jumlah entri total dari End of
// Central Directory (termasuk rantai zip64 bila medan 16-bit jenuh)
// tanpa mematerialisasi direktori. known=false berarti EOCD tidak
// terbaca meyakinkan; pemanggil jatuh ke pemeriksaan sesudah
// zip.NewReader seperti sebelumnya.
func npzDeclaredEntryCount(file *os.File, size int64) (int64, bool) {
	const maxComment = 65535
	if size < 22 {
		return 0, false
	}
	tailLen := size
	if tailLen > 22+maxComment {
		tailLen = 22 + maxComment
	}
	tail := make([]byte, int(tailLen))
	if _, err := file.ReadAt(tail, size-tailLen); err != nil {
		return 0, false
	}
	sig := []byte{0x50, 0x4b, 0x05, 0x06}
	for i := len(tail) - 22; i >= 0; i-- {
		if tail[i] != sig[0] || tail[i+1] != sig[1] || tail[i+2] != sig[2] || tail[i+3] != sig[3] {
			continue
		}
		commentLen := int64(binary.LittleEndian.Uint16(tail[i+20 : i+22]))
		eocdPos := size - tailLen + int64(i)
		if eocdPos+22+commentLen != size {
			continue
		}
		total := int64(binary.LittleEndian.Uint16(tail[i+10 : i+12]))
		if total != 0xFFFF {
			return total, true
		}
		// Zip64: locator 20 byte tepat sebelum EOCD menunjuk record
		// EOCD64; jumlah total adalah uint64 pada offset 32 di record itu.
		locatorPos := eocdPos - 20
		if locatorPos < 0 {
			return 0, false
		}
		var locator [20]byte
		if _, err := file.ReadAt(locator[:], locatorPos); err != nil {
			return 0, false
		}
		if locator[0] != 0x50 || locator[1] != 0x4b || locator[2] != 0x06 || locator[3] != 0x07 {
			return 0, false
		}
		eocd64Pos := int64(binary.LittleEndian.Uint64(locator[8:16]))
		if eocd64Pos < 0 || eocd64Pos+56 > size {
			return 0, false
		}
		var record [56]byte
		if _, err := file.ReadAt(record[:], eocd64Pos); err != nil {
			return 0, false
		}
		if record[0] != 0x50 || record[1] != 0x4b || record[2] != 0x06 || record[3] != 0x06 {
			return 0, false
		}
		total64 := binary.LittleEndian.Uint64(record[32:40])
		if total64 > uint64(^uint64(0)>>1) {
			return int64(^uint64(0) >> 1), true
		}
		return int64(total64), true
	}
	return 0, false
}

// Close menutup berkas arsip secara idempotent.
func (h *npzArtifactHandle) Close() error {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		return nil
	}
	h.closed = true
	err := h.file.Close()
	h.file = nil
	return err
}
