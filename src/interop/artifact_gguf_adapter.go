package interop

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// GGUFArtifactAdapter adalah adapter kontrak tipis untuk parser GGUF
// yang sudah ada. Ia tidak menggantikan GGUFModelLoader: adapter ini
// hanya mengekspos inspeksi kontainer, manifest tensor kanonik, dan
// pembacaan tensor sebagai float32 yang ter-dedekuantisasi untuk tipe
// GGML yang memiliki decoder referensi. Payload packed/lazy tetap milik
// jalur inference yang ada.
type GGUFArtifactAdapter struct {
	contract ArtifactContractLimits
	parser   GGUFLimits
}

// NewGGUFArtifactAdapter membuat adapter GGUF dengan budget kontrak dan
// parser yang eksplisit. Budget efektif adalah irisan kedua budget
// untuk dimensi yang dimiliki parser; dimensi, elemen, dan metadata
// ditegakkan adapter terhadap manifest kanonik sebelum handle
// diterbitkan.
func NewGGUFArtifactAdapter(contractLimits ArtifactContractLimits, fileLimits GGUFLimits) (*GGUFArtifactAdapter, error) {
	if err := contractLimits.Validate(); err != nil {
		return nil, err
	}
	if err := fileLimits.Validate(); err != nil {
		return nil, err
	}
	if contractLimits.MaxDecompressedBytes != 0 {
		return nil, fmt.Errorf("%w: gguf artifact adapter does not decompress; decompressed-byte budget must be zero", errs.ErrInvalidArgument)
	}
	parser := fileLimits
	parser.MaxFileBytes = minArtifactInt64(parser.MaxFileBytes, contractLimits.MaxTotalBytes)
	parser.MaxTensors = min(parser.MaxTensors, contractLimits.MaxTensors)
	parser.MaxStringBytes = min(parser.MaxStringBytes, contractLimits.MaxStringBytes)
	parser.MaxDims = min(parser.MaxDims, contractLimits.MaxRank)
	parser.MaxTensorElements = minArtifactInt64(parser.MaxTensorElements, contractLimits.MaxElements)
	effective := contractLimits
	effective.MaxHeaderBytes = minArtifactInt64(effective.MaxHeaderBytes, parser.MaxFileBytes)
	effective.MaxTensors = parser.MaxTensors
	effective.MaxRank = parser.MaxDims
	effective.MaxElements = parser.MaxTensorElements
	effective.MaxStringBytes = parser.MaxStringBytes
	effective.MaxTotalBytes = parser.MaxFileBytes
	return &GGUFArtifactAdapter{contract: effective, parser: parser}, nil
}

// NewDefaultGGUFArtifactAdapter membuat adapter GGUF dengan batas default.
func NewDefaultGGUFArtifactAdapter() (*GGUFArtifactAdapter, error) {
	return NewGGUFArtifactAdapter(DefaultArtifactContractLimits(), DefaultGGUFLimits())
}

// Format mengembalikan format adapter.
func (a *GGUFArtifactAdapter) Format() ArtifactFormatID { return ArtifactFormatGGUF }

// Kind mengembalikan jenis taksonomi adapter.
func (a *GGUFArtifactAdapter) Kind() ArtifactKind { return ArtifactKindStorage }

// VersionRange mengembalikan rentang versi GGUF yang diterima parser.
func (a *GGUFArtifactAdapter) VersionRange() ArtifactVersionRange {
	return ArtifactVersionRange{Min: ggufMinVersion, Max: ggufMaxVersion}
}

// Capabilities melaporkan kemampuan sebenarnya adapter ini. Tensor yang
// dibaca selalu berupa tensor float32 owned hasil dekuantisasi Pure Go;
// tipe GGML size-only tanpa decoder dilaporkan sebagai unsupported saat
// dibaca, bukan disembunyikan.
func (a *GGUFArtifactAdapter) Capabilities() ArtifactCapabilities {
	return ArtifactCapabilities{
		ArtifactReadable: true,
		TensorReadable:   true,
		LoadingMode:      ArtifactLoadingOnDemand,
	}
}

// Limits melaporkan budget efektif adapter ini.
func (a *GGUFArtifactAdapter) Limits() ArtifactContractLimits { return a.contract }

// AdapterStatus melaporkan status kompatibilitas adapter GGUF beserta
// bukti lokalnya.
func (a *GGUFArtifactAdapter) AdapterStatus() ArtifactAdapterStatus {
	return declaredArtifactAdapterStatus(a, StatusExperimental, []string{
		"docs/public/guides/MODEL_INTEROP.md#universal-artifact-contract-task_38",
		"src/interop/artifact_conformance_test.go:TestArtifactAdapterConformance",
		"src/interop/gguf_test.go:TestGGUFParseGoldenFile",
	})
}

func ggufReversedDimensions(dims []uint64) ([]int64, error) {
	reversed := make([]int64, len(dims))
	for i, dim := range dims {
		if dim > uint64(math.MaxInt64) {
			return nil, fmt.Errorf("%w: GGUF tensor dimension %d overflows int64", errs.ErrShapeOverflow, dim)
		}
		reversed[len(dims)-1-i] = int64(dim)
	}
	return reversed, nil
}

func ggufQuantizationBits(typ GGMLType) int {
	name := typ.String()
	if len(name) < 2 || name[0] != 'Q' {
		return 0
	}
	end := 1
	for end < len(name) && name[end] >= '0' && name[end] <= '9' {
		end++
	}
	bits, err := strconv.Atoi(name[1:end])
	if err != nil {
		return 0
	}
	return bits
}

func ggufCanonicalTensor(info GGUFTensorInfo, base string) (CanonicalTensor, error) {
	shape, err := ggufReversedDimensions(info.Dimensions)
	if err != nil {
		return CanonicalTensor{}, err
	}
	canonical := CanonicalTensor{
		Name:       info.Name,
		Shape:      shape,
		Layout:     "contiguous",
		ByteOrder:  "little",
		File:       base,
		ByteOffset: info.AbsoluteOffset,
		ByteSize:   info.ByteSize,
	}
	switch info.Type {
	case GGMLTypeF32:
		canonical.DType = "float32"
		canonical.StorageEncoding = "raw"
	case GGMLTypeF16:
		canonical.DType = "float16"
		canonical.StorageEncoding = "raw"
	case GGMLTypeBF16:
		// BF16 adalah dtype mentah tersendiri, bukan encoding blok
		// terkuantisasi: jangan masuk ke cabang ggml-block di bawah.
		canonical.DType = "bfloat16"
		canonical.StorageEncoding = "raw"
	default:
		lower := strings.ToLower(info.Type.String())
		blockElements, _, ok := info.Type.BlockLayout()
		if !ok {
			return CanonicalTensor{}, fmt.Errorf("%w: GGUF tensor type %s is not registered", errs.ErrUnsupportedOperation, info.Type)
		}
		canonical.DType = lower
		canonical.StorageEncoding = "ggml-block"
		canonical.Quantization = &ArtifactQuantization{
			Encoding:     "ggml-" + lower,
			Bits:         ggufQuantizationBits(info.Type),
			GroupSize:    blockElements,
			WeightDType:  lower,
			ComputeDType: "float32",
		}
	}
	return canonical, nil
}

func ggufMetadataBytes(file *GGUFFile) (int64, error) {
	var total int64
	add := func(amount int64) error {
		next, err := checkedArtifactAdd(total, amount)
		if err != nil {
			return err
		}
		total = next
		return nil
	}
	var walk func(value GGUFValue) error
	walk = func(value GGUFValue) error {
		if err := add(8); err != nil {
			return err
		}
		switch value.Type {
		case GGUFValueString:
			return add(int64(len(value.String)))
		case GGUFValueArray:
			if err := add(8); err != nil {
				return err
			}
			for _, elem := range value.Array {
				if err := walk(elem); err != nil {
					return err
				}
			}
		}
		return nil
	}
	for _, key := range file.MetadataKeys() {
		if err := add(int64(len(key))); err != nil {
			return 0, err
		}
		value, ok := file.Metadata(key)
		if !ok {
			return 0, fmt.Errorf("%w: GGUF metadata key %q disappeared", errs.ErrInvalidState, key)
		}
		if err := walk(value); err != nil {
			return 0, err
		}
	}
	return total, nil
}

func (a *GGUFArtifactAdapter) buildInspection(file *GGUFFile, base string, size int64) (ArtifactInspection, error) {
	names := file.TensorNames()
	sort.Strings(names)
	tensors := make([]CanonicalTensor, 0, len(names))
	for _, name := range names {
		info, ok := file.Tensor(name)
		if !ok {
			return ArtifactInspection{}, fmt.Errorf("%w: GGUF tensor %q disappeared during inspection", errs.ErrInvalidState, name)
		}
		canonical, err := ggufCanonicalTensor(info, base)
		if err != nil {
			return ArtifactInspection{}, err
		}
		tensors = append(tensors, canonical)
	}
	fileEntry := ArtifactFile{Name: base, Role: ArtifactFileRoleWeights, SizeBytes: size}
	tensorManifest := &CanonicalTensorManifest{
		SchemaVersion: CanonicalTensorManifestSchemaVersion,
		ArtifactID:    artifactSingleFileInspectionID(ArtifactFormatGGUF, base, size, len(tensors)),
		Format:        ArtifactFormatGGUF,
		FormatVersion: strconv.FormatInt(int64(file.Version()), 10),
		Files:         []ArtifactFile{fileEntry},
		Tensors:       tensors,
	}
	metadataBytes, err := ggufMetadataBytes(file)
	if err != nil {
		return ArtifactInspection{}, err
	}
	if err := enforceArtifactMetadataBudget(metadataBytes, a.contract, "gguf_metadata_bytes"); err != nil {
		return ArtifactInspection{}, err
	}
	return buildArtifactSingleFileInspection(
		ArtifactFormatGGUF,
		ArtifactKindStorage,
		int64(file.Version()),
		ArtifactEvidenceContent,
		base,
		size,
		ArtifactFileRoleWeights,
		len(tensors),
		tensorManifest,
		a.contract,
		a.Capabilities(),
	)
}

func (a *GGUFArtifactAdapter) parseAndInspect(ctx context.Context, locator ArtifactLocator) (*GGUFFile, ArtifactInspection, int64, error) {
	if ctx == nil {
		return nil, ArtifactInspection{}, 0, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, ArtifactInspection{}, 0, err
	}
	if err := validateArtifactAdapterLocator(locator, ArtifactFormatGGUF); err != nil {
		return nil, ArtifactInspection{}, 0, err
	}
	info, err := os.Stat(locator.Path)
	if err != nil {
		return nil, ArtifactInspection{}, 0, artifactStatError("stat GGUF artifact", err)
	}
	if info.IsDir() {
		return nil, ArtifactInspection{}, 0, fmt.Errorf("%w: artifact path is a directory", errs.ErrInvalidArgument)
	}
	if !info.Mode().IsRegular() {
		return nil, ArtifactInspection{}, 0, fmt.Errorf("%w: artifact path is not a regular file", errs.ErrInvalidArgument)
	}
	file, err := ParseGGUFFile(locator.Path, a.parser)
	if err != nil {
		return nil, ArtifactInspection{}, 0, artifactAdapterParserError(ArtifactFormatGGUF, 0, err)
	}
	if err := ctx.Err(); err != nil {
		_ = file.Close()
		return nil, ArtifactInspection{}, 0, err
	}
	inspection, err := a.buildInspection(file, filepath.Base(locator.Path), file.Size())
	if err != nil {
		_ = file.Close()
		if IsResourceLimit(err) || errors.Is(err, errs.ErrShapeOverflow) {
			return nil, ArtifactInspection{}, 0, err
		}
		return nil, ArtifactInspection{}, 0, artifactAdapterParserError(ArtifactFormatGGUF, int64(file.Version()), err)
	}
	return file, inspection, info.Size(), nil
}

// Inspect mengurai header dan deskriptor tensor GGUF tanpa
// memmaterialisasi payload tensor.
func (a *GGUFArtifactAdapter) Inspect(ctx context.Context, locator ArtifactLocator) (ArtifactInspection, error) {
	file, inspection, _, err := a.parseAndInspect(ctx, locator)
	if err != nil {
		return ArtifactInspection{}, err
	}
	_ = file.Close()
	if err := ctx.Err(); err != nil {
		return ArtifactInspection{}, err
	}
	return inspection, nil
}

// Open mengurai parser GGUF yang ada dan mempertahankan sumber file di
// dalam handle. Payload tensor hanya dibaca saat ReadTensor dipanggil.
func (a *GGUFArtifactAdapter) Open(ctx context.Context, locator ArtifactLocator) (ArtifactHandle, error) {
	file, inspection, _, err := a.parseAndInspect(ctx, locator)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		_ = file.Close()
		return nil, err
	}
	return &ggufArtifactHandle{inspection: inspection, file: file}, nil
}

type ggufArtifactHandle struct {
	mu         sync.RWMutex
	inspection ArtifactInspection
	file       *GGUFFile
	closed     bool
}

// Inspection mengembalikan salinan inspeksi handle.
func (h *ggufArtifactHandle) Inspection() (ArtifactInspection, error) {
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed {
		return ArtifactInspection{}, fmt.Errorf("%w: GGUF artifact handle is closed", errs.ErrInvalidState)
	}
	return h.inspection.Clone(), nil
}

// ReadTensor mendekuantisasi satu tensor GGML yang memiliki decoder
// menjadi tensor float32 owned yang wajib ditutup pemanggil. Dimensi
// file GGUF dibalik ke urutan logis Go (sumbu tercepat terakhir).
// Tensor yang tidak memiliki decoder menghasilkan
// ErrUnsupportedOperation.
func (h *ggufArtifactHandle) ReadTensor(ctx context.Context, name string) (*tensor.Tensor, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed {
		return nil, fmt.Errorf("%w: GGUF artifact handle is closed", errs.ErrInvalidState)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	info, ok := h.file.Tensor(name)
	if !ok {
		return nil, fmt.Errorf("%w: GGUF tensor %q", errs.ErrMissingWeights, name)
	}
	values, err := h.file.TensorFloat32(name)
	if err != nil {
		return nil, artifactAdapterParserError(ArtifactFormatGGUF, int64(h.file.Version()), err)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	dims, err := ggufReversedDimensions(info.Dimensions)
	if err != nil {
		return nil, err
	}
	return tensor.From(values, dims...)
}

// Close menutup sumber file secara idempotent. Pembacaan yang sedang
// berjalan selesai lebih dulu karena Close mengambil lock tulis.
func (h *ggufArtifactHandle) Close() error {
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
