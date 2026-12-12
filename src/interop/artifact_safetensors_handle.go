package interop

import (
	"context"
	"errors"
	"fmt"
	"os"
	"sort"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

type safetensorsShardSource struct {
	file *os.File
	size int64
}

type safetensorsTensorLocation struct {
	shard  string
	entry  SafetensorsTensor
	offset int64
	size   int64
}

type safetensorsArtifactHandle struct {
	mu         sync.RWMutex
	inspection ArtifactInspection
	shards     map[string]*safetensorsShardSource
	tensors    map[string]safetensorsTensorLocation
	closed     bool
}

// Inspection mengembalikan salinan inspeksi; handle yang sudah ditutup
// mengembalikan ErrInvalidState.
func (h *safetensorsArtifactHandle) Inspection() (ArtifactInspection, error) {
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed {
		return ArtifactInspection{}, fmt.Errorf("%w: safetensors artifact handle is closed", errs.ErrInvalidState)
	}
	return h.inspection.Clone(), nil
}

// ReadTensor membaca tepat rentang byte satu tensor dari berkas sumber
// yang dipertahankan handle dan mendekodenya menjadi tensor owned
// pemanggil. Pembacaan konkuren aman (ReadAt per panggilan); Close
// menunggu pembacaan berjalan selesai lewat lock tulis.
func (h *safetensorsArtifactHandle) ReadTensor(ctx context.Context, name string) (*tensor.Tensor, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	h.mu.RLock()
	defer h.mu.RUnlock()
	if h.closed {
		return nil, fmt.Errorf("%w: safetensors artifact handle is closed", errs.ErrInvalidState)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	location, ok := h.tensors[name]
	if !ok {
		return nil, fmt.Errorf("%w: safetensors tensor %q", errs.ErrMissingWeights, name)
	}
	source := h.shards[location.shard]
	raw := make([]byte, int(location.size))
	if len(raw) > 0 {
		if _, err := source.file.ReadAt(raw, location.offset); err != nil {
			return nil, fmt.Errorf("%w: safetensors tensor %q payload read failed", errs.ErrInvalidState, name)
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return decodeSafetensorsTensor(location.entry, raw)
}

// Close menutup semua berkas sumber secara idempotent dan bergabung
// dalam urutan nama shard yang deterministik.
func (h *safetensorsArtifactHandle) Close() error {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed {
		return nil
	}
	h.closed = true
	names := make([]string, 0, len(h.shards))
	for name := range h.shards {
		names = append(names, name)
	}
	sort.Strings(names)
	var errsList []error
	for _, name := range names {
		if err := h.shards[name].file.Close(); err != nil {
			errsList = append(errsList, err)
		}
	}
	h.shards = nil
	h.tensors = nil
	return errors.Join(errsList...)
}
