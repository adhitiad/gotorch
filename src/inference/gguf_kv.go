package inference

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// kvStateModel adalah kemampuan opsional LoadedModel untuk forward
// inkremental berstate (T30.1), sejajar pola opsional SessionTrackedModel.
// Model yang tidak mengimplementasikannya dipakai lewat jalur
// full-recompute eksplisit di GGUFGenerator. Model hasil GGUFModelLoader
// selalu mengimplementasikannya.
type kvStateModel interface {
	forwardWithKVState(ctx context.Context, inputIDs []int64, state *transformer.KVState) (*tensor.Tensor, error)
	kvStateLayers() int
	kvGeometry() (kvHeads, headDim int64)
}

// forwardWithKVState menjalankan satu langkah inkremental pada model GGUF.
// State hanya berubah bila langkah berhasil penuh (jaminan transformer).
// Tensor logits yang dikembalikan adalah salinan milik pemanggil.
func (m *ggufLoadedModel) forwardWithKVState(ctx context.Context, inputIDs []int64, state *transformer.KVState) (*tensor.Tensor, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := m.AcquireSession(); err != nil {
		return nil, err
	}
	defer m.ReleaseSession()
	if len(inputIDs) == 0 {
		return nil, fmt.Errorf("%w: empty input token ids", errs.ErrInvalidArgument)
	}
	if m == nil || m.model == nil {
		return nil, fmt.Errorf("%w: model is not initialized", errs.ErrInvalidState)
	}
	if m.file == nil {
		return nil, fmt.Errorf("%w: GGUF file is closed", errs.ErrStorageReleased)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := m.ensureBound(ctx); err != nil {
		return nil, err
	}
	tape := autograd.NewTape()
	defer tape.Close()
	nnCtx, err := nn.NewContextWithBorrowedLeaves(tape)
	if err != nil {
		return nil, err
	}
	defer nnCtx.ReleaseComputeRegistry()
	if err := nn.RegisterOperations(tape); err != nil {
		return nil, err
	}
	tokens, err := tensor.From(inputIDs, 1, int64(len(inputIDs)))
	if err != nil {
		return nil, err
	}
	input, err := tape.NewVariable(tokens, false)
	_ = tokens.Close()
	if err != nil {
		return nil, err
	}
	out, err := m.model.ForwardWithKV(nnCtx, input, state)
	if err != nil {
		return nil, err
	}
	return out.Value()
}

func (m *ggufLoadedModel) kvStateLayers() int {
	if m == nil {
		return 0
	}
	m.bindMu.Lock()
	model := m.model
	m.bindMu.Unlock()
	if model == nil {
		return 0
	}
	return int(model.ResolvedConfig().Layers)
}

func (m *ggufLoadedModel) kvGeometry() (int64, int64) {
	if m == nil {
		return 0, 0
	}
	m.bindMu.Lock()
	model := m.model
	m.bindMu.Unlock()
	if model == nil {
		return 0, 0
	}
	return kvGeometryOf(model.ResolvedConfig())
}

// kvGeometryOf menurunkan jumlah KV heads dan head dim dari ModelConfig
// dengan aturan default yang sama seperti resolveModelConfig transformer.
func kvGeometryOf(cfg transformer.ModelConfig) (kvHeads, headDim int64) {
	kvHeads = cfg.KeyValueHeads
	if kvHeads == 0 {
		kvHeads = cfg.QueryHeads
	}
	headDim = cfg.HeadDim
	if headDim == 0 && cfg.QueryHeads > 0 {
		headDim = cfg.HiddenDim / cfg.QueryHeads
	}
	return kvHeads, headDim
}

// closeCacheEntryIfOwned menutup salinan materialisasi dari Get
// mode blok (bug-hunt D2): pada mode blok Get mengembalikan salinan
// milik pemanggil yang wajib ditutup; pada mode legacy entry adalah
// internal cache dan tidak boleh ditutup peminjam.
func closeCacheEntryIfOwned(cache *generation.KVCache, entry *generation.KVCacheEntry) {
	if entry == nil || cache == nil || !cache.UsesBlockAllocator() {
		return
	}
	if entry.Key != nil {
		_ = entry.Key.Close()
	}
	if entry.Value != nil {
		_ = entry.Value.Close()
	}
}

// cacheSeeded melaporkan apakah generation.KVCache sudah berisi konten
// (stream ter-seed dari prefix cache oleh generation.Generator).
func cacheSeeded(cache *generation.KVCache) bool {
	if cache == nil {
		return false
	}
	entry := cache.Get(0)
	seeded := entry != nil && entry.Key != nil
	closeCacheEntryIfOwned(cache, entry)
	return seeded
}

// stateFromGenerationCache merekonstruksi transformer.KVState dari mirror
// generation.KVCache: cache kosong menghasilkan state baru; cache ter-seed
// ditranspose kembali dari layout [batch, seq, kvHeads*headDim] ke layout
// internal attention [batch, kvHeads, seq, headDim].
func stateFromGenerationCache(cache *generation.KVCache, numLayers int, kvHeads, headDim int64) (*transformer.KVState, error) {
	if numLayers <= 0 {
		return nil, fmt.Errorf("%w: KV state needs positive layer count, got %d", errs.ErrInvalidArgument, numLayers)
	}
	if cache == nil || !cacheSeeded(cache) {
		if cache != nil {
			for i := 1; i < numLayers; i++ {
				entry := cache.Get(i)
				seededLayer := entry != nil && entry.Key != nil
				closeCacheEntryIfOwned(cache, entry)
				if seededLayer {
					return nil, fmt.Errorf("%w: generation KV cache layer %d seeded while layer 0 is empty", errs.ErrInvalidState, i)
				}
			}
		}
		return transformer.NewKVState(numLayers)
	}
	if kvHeads <= 0 || headDim <= 0 {
		return nil, fmt.Errorf("%w: KV geometry kvHeads=%d headDim=%d is not positive", errs.ErrInvalidArgument, kvHeads, headDim)
	}
	total := kvHeads * headDim
	entries := make([]*transformer.LayerKVState, numLayers)
	var seqLen int64
	cleanup := func() {
		for _, entry := range entries {
			closeKVEntry(entry)
		}
	}
	for i := 0; i < numLayers; i++ {
		entry := cache.Get(i)
		// Salinan mode blok dimiliki pemanggil dan ditutup setelah
		// transposisi selesai (bug-hunt D2) di semua jalur keluar.
		key, value, layerErr := func() (*tensor.Tensor, *tensor.Tensor, error) {
			defer closeCacheEntryIfOwned(cache, entry)
			if entry == nil || entry.Key == nil || entry.Value == nil {
				return nil, nil, fmt.Errorf("%w: generation KV cache layer %d missing in seeded cache", errs.ErrInvalidState, i)
			}
			keyDims, err := cacheEntryDims(entry.Key)
			if err != nil {
				return nil, nil, err
			}
			if len(keyDims) != 3 || keyDims[2] != total {
				return nil, nil, fmt.Errorf("%w: generation KV cache layer %d key shape %v, want [batch, seq, %d]", errs.ErrInvalidShape, i, keyDims, total)
			}
			if i == 0 {
				seqLen = keyDims[1]
			} else if seqLen != keyDims[1] {
				return nil, nil, fmt.Errorf("%w: generation KV cache layer %d seq %d differs from layer 0 seq %d", errs.ErrInvalidState, i, keyDims[1], seqLen)
			}
			key, err := transposeKVFromCache(entry.Key, kvHeads, headDim)
			if err != nil {
				return nil, nil, err
			}
			value, err := transposeKVFromCache(entry.Value, kvHeads, headDim)
			if err != nil {
				_ = key.Close()
				return nil, nil, err
			}
			return key, value, nil
		}()
		if layerErr != nil {
			cleanup()
			return nil, layerErr
		}
		entries[i] = &transformer.LayerKVState{Key: key, Value: value}
	}
	state, err := transformer.NewKVStateFromEntries(entries, seqLen)
	if err != nil {
		cleanup()
		return nil, err
	}
	return state, nil
}

// mirrorKVStateToCache mencerminkan state transformer ke generation.KVCache
// dalam layout cache [batch, seq, kvHeads*headDim] dan mengembalikan panjang
// tercerminkan baru. Pada mode blok (T30.2) hanya delta sejak mirroredLen
// yang di-Append (tulis O(delta+block)); pada mode legacy seluruh state
// ditulis ulang via TrySet. Mirror hanya dilakukan bila cache dialokasikan
// sejumlah layer model (jalur Generator menyetelnya lewat NumCacheLayers;
// cache manual 0-layer dilewati karena state stream tetap menjadi sumber
// kebenaran untuk langkah berikut). Kegagalan tulis berarti stream harus
// dibatalkan pemanggil (state transformer sudah maju, mirror tertinggal);
// error dikembalikan eksplisit dan mirroredLen tidak berubah.
func mirrorKVStateToCache(cache *generation.KVCache, state *transformer.KVState, mirroredLen int64) (int64, error) {
	if cache == nil || state == nil || cache.Layers() != state.Layers() {
		return mirroredLen, nil
	}
	if cache.UsesBlockAllocator() {
		newLen := state.Len()
		if newLen < mirroredLen {
			return mirroredLen, fmt.Errorf("%w: KV state length %d shrank below mirrored length %d", errs.ErrInvalidState, newLen, mirroredLen)
		}
		if newLen == mirroredLen {
			return mirroredLen, nil
		}
		count := newLen - mirroredLen
		for i := 0; i < state.Layers(); i++ {
			entry := state.Layer(i)
			if entry == nil || entry.Key == nil || entry.Value == nil {
				return mirroredLen, fmt.Errorf("%w: KV state layer %d is empty at mirrored length %d", errs.ErrInvalidState, i, mirroredLen)
			}
			keyDelta, err := transposeKVRange(entry.Key, mirroredLen, count)
			if err != nil {
				return mirroredLen, err
			}
			valueDelta, err := transposeKVRange(entry.Value, mirroredLen, count)
			if err != nil {
				_ = keyDelta.Close()
				return mirroredLen, err
			}
			if err := cache.Append(i, keyDelta, valueDelta); err != nil {
				_ = keyDelta.Close()
				_ = valueDelta.Close()
				return mirroredLen, err
			}
			// Append sukses: kepemilikan delta berpindah ke cache.
		}
		return newLen, nil
	}
	for i := 0; i < state.Layers(); i++ {
		entry := state.Layer(i)
		if entry == nil || entry.Key == nil || entry.Value == nil {
			continue
		}
		key, err := transposeKVForCache(entry.Key)
		if err != nil {
			return mirroredLen, err
		}
		value, err := transposeKVForCache(entry.Value)
		if err != nil {
			_ = key.Close()
			return mirroredLen, err
		}
		if err := cache.TrySet(i, key, value); err != nil {
			_ = key.Close()
			_ = value.Close()
			return mirroredLen, err
		}
	}
	return state.Len(), nil
}

func closeKVEntry(entry *transformer.LayerKVState) {
	if entry == nil {
		return
	}
	if entry.Key != nil {
		_ = entry.Key.Close()
	}
	if entry.Value != nil {
		_ = entry.Value.Close()
	}
}

func cacheEntryDims(t *tensor.Tensor) ([]int64, error) {
	meta, err := t.Metadata()
	if err != nil {
		return nil, err
	}
	return meta.Shape().Dims(), nil
}
