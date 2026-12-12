package interop

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// NPYArtifactAdapter adalah adapter storage TASK_39 T39.2 untuk satu
// berkas .npy berisi tepat satu array NumPy. Subset format, dtype, dan
// byte order yang diterima adalah yang terdokumentasi di npy.go;
// array object/pickle ditolak. Mode pemuatannya on-demand: Open hanya
// membaca header, dan ReadTensor membaca tepat rentang payload tensor
// yang diminta dari berkas yang sama. Tensor yang dikembalikan owned
// pemanggil dan tetap sah setelah handle ditutup.
type NPYArtifactAdapter struct {
	contract ArtifactContractLimits
}

// NewNPYArtifactAdapter membuat adapter NPY dengan budget kontrak
// eksplisit. NPY tidak terkompresi, jadi budget dekompresi wajib nol.
func NewNPYArtifactAdapter(contractLimits ArtifactContractLimits) (*NPYArtifactAdapter, error) {
	if err := contractLimits.Validate(); err != nil {
		return nil, err
	}
	if contractLimits.MaxDecompressedBytes != 0 {
		return nil, fmt.Errorf("%w: npy artifact adapter does not decompress; decompressed-byte budget must be zero", errs.ErrInvalidArgument)
	}
	return &NPYArtifactAdapter{contract: contractLimits}, nil
}

// NewDefaultNPYArtifactAdapter membuat adapter NPY dengan batas default.
func NewDefaultNPYArtifactAdapter() (*NPYArtifactAdapter, error) {
	return NewNPYArtifactAdapter(DefaultArtifactContractLimits())
}

// Format mengembalikan format adapter.
func (a *NPYArtifactAdapter) Format() ArtifactFormatID { return ArtifactFormatNPY }

// Kind mengembalikan jenis taksonomi adapter.
func (a *NPYArtifactAdapter) Kind() ArtifactKind { return ArtifactKindStorage }

// VersionRange mengembalikan rentang mayor format NPY yang diterima.
func (a *NPYArtifactAdapter) VersionRange() ArtifactVersionRange {
	return ArtifactVersionRange{Min: 1, Max: 3}
}

// Capabilities melaporkan kemampuan sebenarnya adapter NPY.
func (a *NPYArtifactAdapter) Capabilities() ArtifactCapabilities {
	return ArtifactCapabilities{
		ArtifactReadable: true,
		TensorReadable:   true,
		LoadingMode:      ArtifactLoadingOnDemand,
	}
}

// Limits melaporkan budget efektif adapter ini.
func (a *NPYArtifactAdapter) Limits() ArtifactContractLimits { return a.contract }

// AdapterStatus melaporkan status kompatibilitas adapter NPY.
func (a *NPYArtifactAdapter) AdapterStatus() ArtifactAdapterStatus {
	return declaredArtifactAdapterStatus(a, StatusExperimental, []string{
		"src/interop/artifact_conformance_test.go:TestArtifactAdapterConformance",
		"src/interop/artifact_npy_test.go:TestNPYAdapterInspectOpenReadAndLifecycle",
		"src/interop/npy.go:readNPYHeader",
	})
}

func npyTensorNameFromPath(path string) (string, error) {
	base := filepath.Base(path)
	name := strings.TrimSuffix(base, ".npy")
	if name == "" || name == "." || name == ".." {
		return "", fmt.Errorf("%w: NPY file name %q does not yield a tensor name", errs.ErrInvalidArgument, base)
	}
	return name, nil
}

func npyCanonicalTensor(parsed parsedNPYHeader, name, file string, byteOffset, byteSize int64, encoding string) CanonicalTensor {
	canonical := CanonicalTensor{
		Name:            name,
		Shape:           append([]int64(nil), parsed.Shape...),
		DType:           parsed.DType.String(),
		Layout:          "contiguous",
		ByteOrder:       parsed.ByteOrderName,
		StorageEncoding: encoding,
		File:            file,
		ByteOffset:      byteOffset,
		ByteSize:        byteSize,
	}
	if parsed.Fortran && len(parsed.Shape) > 1 {
		canonical.Layout = "strided"
		canonical.Strides = fortranStrides(parsed.Shape)
	}
	return canonical
}

type npyParsedFile struct {
	inspection ArtifactInspection
	parsed     parsedNPYHeader
	tensorName string
	size       int64
	base       string
}

func (a *NPYArtifactAdapter) parseNPYFile(ctx context.Context, locator ArtifactLocator) (*npyParsedFile, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := validateArtifactAdapterLocator(locator, ArtifactFormatNPY); err != nil {
		return nil, err
	}
	info, err := os.Stat(locator.Path)
	if err != nil {
		return nil, artifactStatError("stat NPY artifact", err)
	}
	if info.IsDir() {
		return nil, fmt.Errorf("%w: artifact path is a directory", errs.ErrInvalidArgument)
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("%w: artifact path is not a regular file", errs.ErrInvalidArgument)
	}
	if info.Size() > a.contract.MaxTotalBytes {
		return nil, &ResourceLimitError{Limit: "npy_file_bytes", Actual: info.Size(), Allowed: a.contract.MaxTotalBytes}
	}
	file, err := os.Open(locator.Path)
	if err != nil {
		return nil, artifactStatError("open NPY artifact", err)
	}
	parsed, err := readNPYHeader(file, a.contract, info.Size())
	_ = file.Close()
	if err != nil {
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) || IsResourceLimit(err) {
			return nil, err
		}
		return nil, artifactAdapterParserError(ArtifactFormatNPY, int64(parsed.VersionMajor), err)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	name, err := npyTensorNameFromPath(locator.Path)
	if err != nil {
		return nil, err
	}
	base := filepath.Base(locator.Path)
	tensorManifest := &CanonicalTensorManifest{
		SchemaVersion: CanonicalTensorManifestSchemaVersion,
		ArtifactID:    artifactSingleFileInspectionID(ArtifactFormatNPY, base, info.Size(), 1),
		Format:        ArtifactFormatNPY,
		FormatVersion: fmt.Sprintf("%d", parsed.VersionMajor),
		Files:         []ArtifactFile{{Name: base, Role: ArtifactFileRoleWeights, SizeBytes: info.Size()}},
		Tensors:       []CanonicalTensor{npyCanonicalTensor(parsed, name, base, parsed.DataOffset, parsed.PayloadBytes, "raw")},
	}
	inspection, err := buildArtifactSingleFileInspection(
		ArtifactFormatNPY, ArtifactKindStorage, int64(parsed.VersionMajor), ArtifactEvidenceContent,
		base, info.Size(), ArtifactFileRoleWeights, 1, tensorManifest, a.contract, a.Capabilities(),
	)
	if err != nil {
		return nil, err
	}
	return &npyParsedFile{inspection: inspection, parsed: parsed, tensorName: name, size: info.Size(), base: base}, nil
}

// Inspect membaca tepat header NPY (terbatas budget) tanpa payload.
func (a *NPYArtifactAdapter) Inspect(ctx context.Context, locator ArtifactLocator) (ArtifactInspection, error) {
	parsedFile, err := a.parseNPYFile(ctx, locator)
	if err != nil {
		return ArtifactInspection{}, err
	}
	return parsedFile.inspection, nil
}

// Open memvalidasi header lalu membuka berkas; payload hanya dibaca
// saat ReadTensor dipanggil. Kegagalan tidak menerbitkan handle.
func (a *NPYArtifactAdapter) Open(ctx context.Context, locator ArtifactLocator) (ArtifactHandle, error) {
	parsedFile, err := a.parseNPYFile(ctx, locator)
	if err != nil {
		return nil, err
	}
	file, err := os.Open(locator.Path)
	if err != nil {
		return nil, artifactStatError("open NPY artifact", err)
	}
	info, err := file.Stat()
	if err != nil || info.Size() != parsedFile.size {
		_ = file.Close()
		return nil, fmt.Errorf("%w: NPY artifact changed size while opening", errs.ErrInvalidState)
	}
	if err := ctx.Err(); err != nil {
		_ = file.Close()
		return nil, err
	}
	return &npyArtifactHandle{inspection: parsedFile.inspection, file: file, parsed: parsedFile.parsed, tensorName: parsedFile.tensorName}, nil
}

type npyArtifactHandle struct {
	mu         sync.RWMutex
	inspection ArtifactInspection
	file       *os.File
	parsed     parsedNPYHeader
	tensorName string
	closed     bool
}

// Inspection mengembalikan salinan inspeksi handle.
func (h *npyArtifactHandle) Inspection() (ArtifactInspection, error) {
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed {
		return ArtifactInspection{}, fmt.Errorf("%w: NPY artifact handle is closed", errs.ErrInvalidState)
	}
	return h.inspection.Clone(), nil
}

// ReadTensor membaca hanya rentang payload array berkas ini dan
// mengembalikan tensor owned pemanggil dengan dtype persis payload.
func (h *npyArtifactHandle) ReadTensor(ctx context.Context, name string) (*tensor.Tensor, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed {
		return nil, fmt.Errorf("%w: NPY artifact handle is closed", errs.ErrInvalidState)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if name != h.tensorName {
		return nil, fmt.Errorf("%w: NPY tensor %q", errs.ErrMissingWeights, name)
	}
	payload := make([]byte, int(h.parsed.PayloadBytes))
	if len(payload) > 0 {
		if _, err := h.file.ReadAt(payload, h.parsed.DataOffset); err != nil {
			return nil, fmt.Errorf("%w: NPY payload read failed", errs.ErrInvalidState)
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return decodeTypedPayload(h.parsed.DType, h.parsed.ByteOrder, h.parsed.Shape, payload, h.parsed.Fortran)
}

// Close menutup berkas secara idempotent.
func (h *npyArtifactHandle) Close() error {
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
