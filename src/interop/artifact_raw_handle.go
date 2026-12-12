package interop

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"sort"
	"sync"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

type rawTensorEntry struct {
	spec  *RawTensorManifestTensor
	dtype dtype.DType
	order binary.ByteOrder
}

type rawArtifactHandle struct {
	mu         sync.RWMutex
	inspection ArtifactInspection
	sources    map[string]*rawFileSource
	tensors    map[string]*rawTensorEntry
	closed     bool
}

// Inspection mengembalikan salinan inspeksi handle.
func (h *rawArtifactHandle) Inspection() (ArtifactInspection, error) {
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed {
		return ArtifactInspection{}, fmt.Errorf("%w: raw tensor artifact handle is closed", errs.ErrInvalidState)
	}
	return h.inspection.Clone(), nil
}

// ReadTensor membaca tepat rentang payload tensor, memverifikasi
// SHA-256 rentang itu, lalu mengembalikan tensor owned pemanggil.
// Rentang yang checksum-nya tidak cocok menghasilkan
// ErrIntegrityMismatch tanpa tensor parsial.
func (h *rawArtifactHandle) ReadTensor(ctx context.Context, name string) (*tensor.Tensor, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed {
		return nil, fmt.Errorf("%w: raw tensor artifact handle is closed", errs.ErrInvalidState)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	entry, ok := h.tensors[name]
	if !ok {
		return nil, fmt.Errorf("%w: raw tensor %q", errs.ErrMissingWeights, name)
	}
	source := h.sources[entry.spec.File]
	payload := make([]byte, int(entry.spec.ByteSize))
	if err := readFullAtStorage(source.storage, payload, entry.spec.ByteOffset); err != nil {
		return nil, fmt.Errorf("%w: raw tensor payload read failed", errs.ErrInvalidState)
	}
	sum := sha256.Sum256(payload)
	if hex.EncodeToString(sum[:]) != rawDigestHex(entry.spec.SHA256) {
		return nil, fmt.Errorf("%w: raw tensor %q sha256 mismatch", ErrIntegrityMismatch, name)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return decodeTypedPayload(entry.dtype, entry.order, entry.spec.Shape, payload, false)
}

func readFullAtStorage(source storage.Storage, payload []byte, offset int64) error {
	read := int64(0)
	for read < int64(len(payload)) {
		n, err := source.ReadAt(payload[read:], offset+read)
		read += int64(n)
		if err != nil {
			return err
		}
		if n == 0 {
			return io.EOF
		}
	}
	return nil
}

// Close me-release semua handle storage tepat sekali secara
// idempotent. Tensor yang sudah diterbitkan adalah salinan owned dan
// tidak disentuh Close.
func (h *rawArtifactHandle) Close() error {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		return nil
	}
	h.closed = true
	names := make([]string, 0, len(h.sources))
	for name := range h.sources {
		names = append(names, name)
	}
	sort.Strings(names)
	var errsList []error
	for _, name := range names {
		if err := h.sources[name].storage.Release(); err != nil {
			errsList = append(errsList, err)
		}
	}
	h.sources = nil
	return errors.Join(errsList...)
}

// canonicalDTypeFromToken memetakan token dtype kanonik kembali ke
// dtype.DType. Token tak dikenal menghasilkan false.
func canonicalDTypeFromToken(token string) (dtype.DType, bool) {
	for _, value := range []dtype.DType{
		dtype.Bool, dtype.Int8, dtype.Int16, dtype.Int32, dtype.Int64,
		dtype.Uint8, dtype.Uint16, dtype.Uint32, dtype.Uint64,
		dtype.Float16, dtype.BFloat16, dtype.Float32, dtype.Float64,
		dtype.Complex64, dtype.Complex128,
	} {
		if value.String() == token {
			return value, true
		}
	}
	return dtype.Invalid, false
}
