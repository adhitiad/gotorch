package interop

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// ONNXArtifactAdapter adalah adapter kontrak tipis untuk importer ONNX
// yang sudah ada. Adapter ini hanya mengekspos graph yang telah diurai
// dan divalidasi; eksekusi tetap milik ONNXExecutor dan closures
// operator yang terdaftar secara terpisah. Data eksternal tidak
// diselesaikan oleh adapter ini: model dengan initializer eksternal
// harus tetap memakai ImportONNX/ParseONNXWithBaseDir secara langsung
// sampai manifest eksternal dapat dinyatakan secara eksplisit.
type ONNXArtifactAdapter struct {
	contract ArtifactContractLimits
	parser   ONNXLimits
}

// NewONNXArtifactAdapter membuat adapter ONNX dengan budget kontrak dan
// parser yang eksplisit. Budget efektif adalah irisan kedua budget
// untuk dimensi yang dimiliki parser. Adapter menolak
// AllowExternalData karena locator kontrak hanya menunjuk satu berkas
// dan tidak mendeklarasikan file data eksternal.
func NewONNXArtifactAdapter(contractLimits ArtifactContractLimits, fileLimits ONNXLimits) (*ONNXArtifactAdapter, error) {
	if err := contractLimits.Validate(); err != nil {
		return nil, err
	}
	if err := fileLimits.Validate(); err != nil {
		return nil, err
	}
	if contractLimits.MaxDecompressedBytes != 0 {
		return nil, fmt.Errorf("%w: onnx artifact adapter does not decompress; decompressed-byte budget must be zero", errs.ErrInvalidArgument)
	}
	if fileLimits.AllowExternalData {
		return nil, fmt.Errorf("%w: onnx artifact adapter does not resolve external data; use the direct ONNX importer for external-data models", errs.ErrUnsupportedOperation)
	}
	parser := fileLimits
	parser.MaxFileBytes = minArtifactInt64(parser.MaxFileBytes, contractLimits.MaxTotalBytes)
	parser.MaxTensors = min(parser.MaxTensors, contractLimits.MaxTensors)
	parser.MaxDims = min(parser.MaxDims, contractLimits.MaxRank)
	parser.MaxElements = minArtifactInt64(parser.MaxElements, contractLimits.MaxElements)
	parser.MaxStringBytes = min(parser.MaxStringBytes, contractLimits.MaxStringBytes)
	parser.MaxDepth = min(parser.MaxDepth, contractLimits.MaxParserDepth)
	if int64(parser.MaxMessageBytes) > parser.MaxFileBytes {
		parser.MaxMessageBytes = int(parser.MaxFileBytes)
	}
	effective := contractLimits
	effective.MaxHeaderBytes = minArtifactInt64(effective.MaxHeaderBytes, parser.MaxFileBytes)
	effective.MaxTensors = parser.MaxTensors
	effective.MaxRank = parser.MaxDims
	effective.MaxDimension = minArtifactInt64(effective.MaxDimension, parser.MaxElements)
	effective.MaxElements = parser.MaxElements
	effective.MaxStringBytes = parser.MaxStringBytes
	effective.MaxTotalBytes = parser.MaxFileBytes
	effective.MaxParserDepth = parser.MaxDepth
	return &ONNXArtifactAdapter{contract: effective, parser: parser}, nil
}

// NewDefaultONNXArtifactAdapter membuat adapter ONNX dengan batas default.
func NewDefaultONNXArtifactAdapter() (*ONNXArtifactAdapter, error) {
	return NewONNXArtifactAdapter(DefaultArtifactContractLimits(), DefaultONNXLimits())
}

// Format mengembalikan format adapter.
func (a *ONNXArtifactAdapter) Format() ArtifactFormatID { return ArtifactFormatONNX }

// Kind mengembalikan jenis taksonomi adapter.
func (a *ONNXArtifactAdapter) Kind() ArtifactKind { return ArtifactKindGraph }

// VersionRange mengembalikan rentang IR ONNX yang diterima importer.
func (a *ONNXArtifactAdapter) VersionRange() ArtifactVersionRange {
	return ArtifactVersionRange{Min: MinONNXIRVersion, Max: MaxONNXIRVersion}
}

// Capabilities melaporkan kemampuan sebenarnya adapter ini. Graph dapat
// dibaca dan initializer dapat diakses melalui ONNXModel owned yang
// diterbitkan ReadGraph per panggilan, tetapi adapter ini tidak
// mengklaim perakitan model atau eksekusi; keduanya adalah jalur
// terpisah dengan bukti tersendiri.
func (a *ONNXArtifactAdapter) Capabilities() ArtifactCapabilities {
	return ArtifactCapabilities{
		ArtifactReadable: true,
		TensorReadable:   true,
		LoadingMode:      ArtifactLoadingEager,
	}
}

// Limits melaporkan budget efektif adapter ini.
func (a *ONNXArtifactAdapter) Limits() ArtifactContractLimits { return a.contract }

// AdapterStatus melaporkan status kompatibilitas adapter ONNX beserta
// bukti lokalnya.
func (a *ONNXArtifactAdapter) AdapterStatus() ArtifactAdapterStatus {
	return declaredArtifactAdapterStatus(a, StatusExperimental, []string{
		"docs/public/guides/MODEL_INTEROP.md#universal-artifact-contract-task_38",
		"src/interop/artifact_conformance_test.go:TestArtifactAdapterConformance",
		"src/interop/onnx_compatibility_test.go:TestT113ONNXShapeInference",
	})
}

func onnxMetadataBytes(model *ONNXModel) (int64, error) {
	var total int64
	addString := func(value string) error {
		next, err := checkedArtifactAdd(total, int64(len(value)))
		if err != nil {
			return err
		}
		total = next
		return nil
	}
	addCount := func(count int64) error {
		next, err := checkedArtifactAdd(total, count*8)
		if err != nil {
			return err
		}
		total = next
		return nil
	}
	if err := addString(model.Name); err != nil {
		return 0, err
	}
	for _, value := range model.InputsCopy() {
		if err := addString(value.Name); err != nil {
			return 0, err
		}
		if err := addCount(int64(len(value.Shape))); err != nil {
			return 0, err
		}
	}
	for _, value := range model.OutputsCopy() {
		if err := addString(value.Name); err != nil {
			return 0, err
		}
		if err := addCount(int64(len(value.Shape))); err != nil {
			return 0, err
		}
	}
	for _, node := range model.NodesCopy() {
		if err := addString(node.Name); err != nil {
			return 0, err
		}
		if err := addString(node.OpType); err != nil {
			return 0, err
		}
		for _, name := range node.Inputs {
			if err := addString(name); err != nil {
				return 0, err
			}
		}
		for _, name := range node.Outputs {
			if err := addString(name); err != nil {
				return 0, err
			}
		}
		for name, attribute := range node.Attributes {
			if err := addString(name); err != nil {
				return 0, err
			}
			if attribute.Kind == ONNXAttributeString {
				if err := addString(attribute.Text); err != nil {
					return 0, err
				}
			}
			if err := addCount(int64(len(attribute.Ints) + len(attribute.Floats))); err != nil {
				return 0, err
			}
		}
	}
	for _, name := range model.InitializerNames() {
		if err := addString(name); err != nil {
			return 0, err
		}
	}
	return total, nil
}

func (a *ONNXArtifactAdapter) validateModel(model *ONNXModel) error {
	if len(model.InitializerNames()) > a.contract.MaxTensors {
		return &ResourceLimitError{Limit: "onnx_initializer_count", Actual: int64(len(model.InitializerNames())), Allowed: int64(a.contract.MaxTensors)}
	}
	for _, info := range model.InputsCopy() {
		if err := validateArtifactShapeBudget(info.Name, info.Shape, a.contract, !info.ShapeKnown); err != nil {
			return err
		}
	}
	for _, info := range model.OutputsCopy() {
		if err := validateArtifactShapeBudget(info.Name, info.Shape, a.contract, !info.ShapeKnown); err != nil {
			return err
		}
	}
	for _, name := range model.InitializerNames() {
		dims, ok := model.ValueShape(name)
		if !ok {
			return fmt.Errorf("%w: ONNX initializer %q has no validated shape", errs.ErrInvalidState, name)
		}
		if err := validateArtifactShapeBudget(name, dims, a.contract, false); err != nil {
			return err
		}
	}
	metadataBytes, err := onnxMetadataBytes(model)
	if err != nil {
		return err
	}
	return enforceArtifactMetadataBudget(metadataBytes, a.contract, "onnx_metadata_bytes")
}

func (a *ONNXArtifactAdapter) buildInspection(model *ONNXModel, base string, size int64) (ArtifactInspection, error) {
	return buildArtifactSingleFileInspection(
		ArtifactFormatONNX,
		ArtifactKindGraph,
		model.IRVersion,
		ArtifactEvidenceContent,
		base,
		size,
		ArtifactFileRoleGraph,
		len(model.InitializerNames()),
		nil,
		a.contract,
		a.Capabilities(),
	)
}

func (a *ONNXArtifactAdapter) parseONNX(ctx context.Context, locator ArtifactLocator) (*ONNXModel, ArtifactInspection, error) {
	if ctx == nil {
		return nil, ArtifactInspection{}, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, ArtifactInspection{}, err
	}
	if err := validateArtifactAdapterLocator(locator, ArtifactFormatONNX); err != nil {
		return nil, ArtifactInspection{}, err
	}
	before, err := os.Stat(locator.Path)
	if err != nil {
		return nil, ArtifactInspection{}, artifactStatError("stat ONNX artifact", err)
	}
	if before.IsDir() {
		return nil, ArtifactInspection{}, fmt.Errorf("%w: artifact path is a directory", errs.ErrInvalidArgument)
	}
	if !before.Mode().IsRegular() {
		return nil, ArtifactInspection{}, fmt.Errorf("%w: artifact path is not a regular file", errs.ErrInvalidArgument)
	}
	model, err := ImportONNX(locator.Path, a.parser)
	if err != nil {
		return nil, ArtifactInspection{}, artifactAdapterParserError(ArtifactFormatONNX, 0, err)
	}
	after, err := os.Stat(locator.Path)
	if err != nil {
		_ = model.Close()
		return nil, ArtifactInspection{}, artifactStatError("stat ONNX artifact", err)
	}
	if before.Size() != after.Size() {
		_ = model.Close()
		return nil, ArtifactInspection{}, fmt.Errorf("%w: ONNX artifact changed size while reading", errs.ErrInvalidState)
	}
	if err := ctx.Err(); err != nil {
		_ = model.Close()
		return nil, ArtifactInspection{}, err
	}
	if err := a.validateModel(model); err != nil {
		_ = model.Close()
		if IsResourceLimit(err) {
			return nil, ArtifactInspection{}, err
		}
		return nil, ArtifactInspection{}, artifactAdapterParserError(ArtifactFormatONNX, model.IRVersion, err)
	}
	inspection, err := a.buildInspection(model, filepath.Base(locator.Path), after.Size())
	if err != nil {
		_ = model.Close()
		return nil, ArtifactInspection{}, err
	}
	return model, inspection, nil
}

// Inspect mengurai dan memvalidasi graph ONNX secara penuh. Tidak
// seperti SafeTensors/GGUF, importer ONNX yang ada tidak memiliki jalur
// header-only, jadi inspeksi adapter melakukan parse yang sama dengan
// Open tetapi segera menutup model hasil parse.
func (a *ONNXArtifactAdapter) Inspect(ctx context.Context, locator ArtifactLocator) (ArtifactInspection, error) {
	model, inspection, err := a.parseONNX(ctx, locator)
	if err != nil {
		return ArtifactInspection{}, err
	}
	_ = model.Close()
	if err := ctx.Err(); err != nil {
		return ArtifactInspection{}, err
	}
	return inspection, nil
}

// Open mengurai graph sekali untuk validasi dan inspeksi, lalu menutup
// model hasil parse tersebut. Handle tidak mempertahankan model hidup:
// setiap ReadGraph mengimpor ulang berkas dan menerbitkan model owned
// yang wajib ditutup pemanggil (lihat GraphArtifactHandle), sehingga
// tidak ada race antara peminjam graph dan Close handle.
func (a *ONNXArtifactAdapter) Open(ctx context.Context, locator ArtifactLocator) (ArtifactHandle, error) {
	model, inspection, err := a.parseONNX(ctx, locator)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		_ = model.Close()
		return nil, err
	}
	_ = model.Close()
	return &onnxArtifactHandle{
		inspection: inspection,
		adapter:    a,
		path:       locator.Path,
		size:       inspection.Detection.Size,
	}, nil
}

type onnxArtifactHandle struct {
	mu         sync.RWMutex
	inspection ArtifactInspection
	adapter    *ONNXArtifactAdapter
	path       string
	size       int64
	closed     bool
}

// Inspection mengembalikan salinan inspeksi handle.
func (h *onnxArtifactHandle) Inspection() (ArtifactInspection, error) {
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed {
		return ArtifactInspection{}, fmt.Errorf("%w: ONNX artifact handle is closed", errs.ErrInvalidState)
	}
	return h.inspection.Clone(), nil
}

// ReadGraph mengimpor ulang berkas pada setiap panggilan dan
// mengembalikan model owned yang wajib ditutup pemanggil. Ukuran
// berkas diperiksa sebelum dan sesudah impor agar perubahan di disk
// tidak diterbitkan sebagai graph dari handle ini.
func (h *onnxArtifactHandle) ReadGraph(ctx context.Context) (*ONNXModel, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed {
		return nil, fmt.Errorf("%w: ONNX artifact handle is closed", errs.ErrInvalidState)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	before, err := os.Stat(h.path)
	if err != nil {
		return nil, artifactStatError("stat ONNX artifact", err)
	}
	if before.Size() != h.size {
		return nil, fmt.Errorf("%w: ONNX artifact changed size after opening", errs.ErrInvalidState)
	}
	model, err := ImportONNX(h.path, h.adapter.parser)
	if err != nil {
		return nil, artifactAdapterParserError(ArtifactFormatONNX, 0, err)
	}
	if err := ctx.Err(); err != nil {
		_ = model.Close()
		return nil, err
	}
	if err := h.adapter.validateModel(model); err != nil {
		_ = model.Close()
		if IsResourceLimit(err) {
			return nil, err
		}
		return nil, artifactAdapterParserError(ArtifactFormatONNX, model.IRVersion, err)
	}
	after, err := os.Stat(h.path)
	if err != nil {
		_ = model.Close()
		return nil, artifactStatError("stat ONNX artifact", err)
	}
	if after.Size() != h.size {
		_ = model.Close()
		return nil, fmt.Errorf("%w: ONNX artifact changed size after opening", errs.ErrInvalidState)
	}
	return model, nil
}

// Close menandai handle tertutup secara idempotent. Model yang sudah
// diterbitkan ReadGraph dimiliki pemanggilnya masing-masing dan tidak
// disentuh oleh Close.
func (h *onnxArtifactHandle) Close() error {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.closed = true
	return nil
}
