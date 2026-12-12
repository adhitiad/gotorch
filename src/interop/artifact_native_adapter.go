package interop

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
)

// NativeArtifactAdapter adalah adapter kontrak tipis untuk kontainer
// native yang sudah ada. Container parser tetap menjadi sumber
// kebenaran untuk digest dan batas header/payload; adapter ini hanya
// membukanya menjadi handle tensor untuk payload nn.StateDict dan
// training.Checkpoint yang dikenal. Payload internal tidak diekspos
// sebagai rentang byte kanonik karena format payload tidak
// mendeklarasikan offset file yang dapat diaudit adapter.
type NativeArtifactAdapter struct {
	contract ArtifactContractLimits
	parser   NativeLimits
}

// NewNativeArtifactAdapter membuat adapter native dengan budget kontrak
// dan parser yang eksplisit. Budget efektif adalah irisan kedua budget
// untuk dimensi yang dimiliki parser.
func NewNativeArtifactAdapter(contractLimits ArtifactContractLimits, fileLimits NativeLimits) (*NativeArtifactAdapter, error) {
	if err := contractLimits.Validate(); err != nil {
		return nil, err
	}
	if err := fileLimits.Validate(); err != nil {
		return nil, err
	}
	if contractLimits.MaxDecompressedBytes != 0 {
		return nil, fmt.Errorf("%w: native artifact adapter does not decompress; decompressed-byte budget must be zero", errs.ErrInvalidArgument)
	}
	parser := fileLimits
	parser.MaxFileBytes = minArtifactInt64(parser.MaxFileBytes, contractLimits.MaxTotalBytes)
	parser.MaxHeaderBytes = minArtifactInt64(parser.MaxHeaderBytes, contractLimits.MaxHeaderBytes)
	parser.MaxPayloadBytes = minArtifactInt64(parser.MaxPayloadBytes, contractLimits.MaxTotalBytes)
	parser.MaxStringBytes = min(parser.MaxStringBytes, contractLimits.MaxStringBytes)
	parser.MaxHeaderBytes = minArtifactInt64(parser.MaxHeaderBytes, parser.MaxFileBytes)
	parser.MaxPayloadBytes = minArtifactInt64(parser.MaxPayloadBytes, parser.MaxFileBytes)
	effective := contractLimits
	effective.MaxHeaderBytes = parser.MaxHeaderBytes
	effective.MaxStringBytes = parser.MaxStringBytes
	effective.MaxTotalBytes = parser.MaxFileBytes
	return &NativeArtifactAdapter{contract: effective, parser: parser}, nil
}

// NewDefaultNativeArtifactAdapter membuat adapter native dengan batas default.
func NewDefaultNativeArtifactAdapter() (*NativeArtifactAdapter, error) {
	return NewNativeArtifactAdapter(DefaultArtifactContractLimits(), DefaultNativeLimits())
}

// Format mengembalikan format adapter.
func (a *NativeArtifactAdapter) Format() ArtifactFormatID { return ArtifactFormatNative }

// Kind mengembalikan jenis taksonomi adapter.
func (a *NativeArtifactAdapter) Kind() ArtifactKind { return ArtifactKindStorage }

// VersionRange mengembalikan rentang versi kontainer native yang diterima.
func (a *NativeArtifactAdapter) VersionRange() ArtifactVersionRange {
	return ArtifactVersionRange{Min: int64(nativeVersion), Max: int64(nativeVersion)}
}

// Capabilities melaporkan kemampuan sebenarnya adapter ini. Tensor
// hanya dapat dibaca setelah payload StateDict atau checkpoint model
// berhasil didekode oleh parser yang sudah ada.
func (a *NativeArtifactAdapter) Capabilities() ArtifactCapabilities {
	return ArtifactCapabilities{
		ArtifactReadable: true,
		TensorReadable:   true,
		LoadingMode:      ArtifactLoadingEager,
	}
}

// Limits melaporkan budget efektif adapter ini.
func (a *NativeArtifactAdapter) Limits() ArtifactContractLimits { return a.contract }

// AdapterStatus melaporkan status kompatibilitas adapter native beserta
// bukti lokalnya.
func (a *NativeArtifactAdapter) AdapterStatus() ArtifactAdapterStatus {
	return declaredArtifactAdapterStatus(a, StatusExperimental, []string{
		"docs/public/guides/MODEL_INTEROP.md#universal-artifact-contract-task_38",
		"src/interop/artifact_conformance_test.go:TestArtifactAdapterConformance",
		"src/interop/native_test.go:TestNativeStateRoundTrip",
	})
}

func (a *NativeArtifactAdapter) parseNative(ctx context.Context, locator ArtifactLocator) (*NativeFile, int64, error) {
	if ctx == nil {
		return nil, 0, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}
	if err := validateArtifactAdapterLocator(locator, ArtifactFormatNative); err != nil {
		return nil, 0, err
	}
	before, err := os.Stat(locator.Path)
	if err != nil {
		return nil, 0, artifactStatError("stat native artifact", err)
	}
	if before.IsDir() {
		return nil, 0, fmt.Errorf("%w: artifact path is a directory", errs.ErrInvalidArgument)
	}
	if !before.Mode().IsRegular() {
		return nil, 0, fmt.Errorf("%w: artifact path is not a regular file", errs.ErrInvalidArgument)
	}
	file, err := ReadNativeFile(locator.Path, a.parser)
	if err != nil {
		return nil, 0, artifactAdapterParserError(ArtifactFormatNative, int64(nativeVersion), err)
	}
	after, err := os.Stat(locator.Path)
	if err != nil {
		return nil, 0, artifactStatError("stat native artifact", err)
	}
	if before.Size() != after.Size() {
		return nil, 0, fmt.Errorf("%w: native artifact changed size while reading", errs.ErrInvalidState)
	}
	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}
	metadataBytes, err := artifactMetadataMapBytes(file.CustomMetadata())
	if err != nil {
		return nil, 0, err
	}
	if err := enforceArtifactMetadataBudget(metadataBytes, a.contract, "native_metadata_bytes"); err != nil {
		return nil, 0, err
	}
	return file, after.Size(), nil
}

func (a *NativeArtifactAdapter) buildInspection(file *NativeFile, base string, size int64) (ArtifactInspection, error) {
	return buildArtifactSingleFileInspection(
		ArtifactFormatNative,
		ArtifactKindStorage,
		int64(file.Version),
		ArtifactEvidenceContent,
		base,
		size,
		ArtifactFileRoleWeights,
		1,
		nil,
		a.contract,
		a.Capabilities(),
	)
}

// Inspect memvalidasi kontainer native, digest header/payload, dan
// metadata tanpa mendekode payload StateDict/checkpoint.
func (a *NativeArtifactAdapter) Inspect(ctx context.Context, locator ArtifactLocator) (ArtifactInspection, error) {
	file, size, err := a.parseNative(ctx, locator)
	if err != nil {
		return ArtifactInspection{}, err
	}
	inspection, err := a.buildInspection(file, filepath.Base(locator.Path), size)
	if err != nil {
		return ArtifactInspection{}, err
	}
	if err := ctx.Err(); err != nil {
		return ArtifactInspection{}, err
	}
	return inspection, nil
}

// Open memvalidasi kontainer lalu mendekode payload yang dikenal
// menjadi StateDict yang dimiliki handle. Kegagalan dekode tidak
// menerbitkan handle parsial.
func (a *NativeArtifactAdapter) Open(ctx context.Context, locator ArtifactLocator) (ArtifactHandle, error) {
	file, size, err := a.parseNative(ctx, locator)
	if err != nil {
		return nil, err
	}
	var state *nn.StateDict
	switch file.Kind {
	case NativeKindState:
		state, err = file.StateDict()
	case NativeKindCheckpoint:
		var checkpointState *nn.StateDict
		checkpoint, checkpointErr := file.Checkpoint()
		if checkpointErr == nil {
			checkpointState = checkpoint.Model
		}
		state, err = checkpointState, checkpointErr
	default:
		return nil, fmt.Errorf("%w: native kind %q is not a state dict or checkpoint", errs.ErrInvalidArgument, file.Kind)
	}
	if err != nil {
		return nil, artifactAdapterParserError(ArtifactFormatNative, int64(file.Version), err)
	}
	if state == nil {
		return nil, fmt.Errorf("%w: native artifact did not contain a tensor state", errs.ErrInvalidState)
	}
	if len(state.Names()) > a.contract.MaxTensors {
		_ = state.Close()
		return nil, &ResourceLimitError{Limit: "native_tensor_count", Actual: int64(len(state.Names())), Allowed: int64(a.contract.MaxTensors)}
	}
	if err := ctx.Err(); err != nil {
		_ = state.Close()
		return nil, err
	}
	inspection, err := a.buildInspection(file, filepath.Base(locator.Path), size)
	if err != nil {
		_ = state.Close()
		return nil, err
	}
	return &nativeArtifactHandle{inspection: inspection, state: state, limits: a.contract}, nil
}

type nativeArtifactHandle struct {
	mu         sync.RWMutex
	inspection ArtifactInspection
	state      *nn.StateDict
	limits     ArtifactContractLimits
	closed     bool
}

// Inspection mengembalikan salinan inspeksi handle.
func (h *nativeArtifactHandle) Inspection() (ArtifactInspection, error) {
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed {
		return ArtifactInspection{}, fmt.Errorf("%w: native artifact handle is closed", errs.ErrInvalidState)
	}
	return h.inspection.Clone(), nil
}

// ReadTensor mengembalikan salinan owned satu tensor dari StateDict
// payload. Pemanggil wajib menutup tensor yang dikembalikan. Tensor
// yang melampaui rank, dimensi, atau budget elemen efektif ditolak dan
// salinannya ditutup sebelum error diterbitkan.
func (h *nativeArtifactHandle) ReadTensor(ctx context.Context, name string) (*tensor.Tensor, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed {
		return nil, fmt.Errorf("%w: native artifact handle is closed", errs.ErrInvalidState)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	found := false
	for _, candidate := range h.state.Names() {
		if candidate == name {
			found = true
			break
		}
	}
	if !found {
		return nil, fmt.Errorf("%w: native tensor %q", errs.ErrMissingWeights, name)
	}
	value, err := h.state.Get(name)
	if err != nil {
		return nil, err
	}
	metadata, err := value.Metadata()
	if err != nil {
		_ = value.Close()
		return nil, err
	}
	if err := validateArtifactShapeBudget(name, metadata.Shape().Dims(), h.limits, false); err != nil {
		_ = value.Close()
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		_ = value.Close()
		return nil, err
	}
	return value, nil
}

// Close menutup StateDict yang dimiliki handle secara idempotent.
func (h *nativeArtifactHandle) Close() error {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		return nil
	}
	h.closed = true
	err := h.state.Close()
	h.state = nil
	return err
}
