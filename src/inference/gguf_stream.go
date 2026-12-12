package inference

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/generation"
	"github.com/adhitiad/gotorch/src/tensor"
	"github.com/adhitiad/gotorch/src/transformer"
)

// ggufStreamState adalah state satu stream generation: state KV
// transformer untuk model inkremental, atau history token untuk jalur
// full-recompute model non-inkremental. Tepat satu dari keduanya terpakai.
type ggufStreamState struct {
	kvState  *transformer.KVState
	history  []int64
	mirrored int64 // panjang state yang sudah tercermin ke generation cache
	// broken menandai stream yang mengalami error setelah state KV
	// terlanjur maju (mirror/normalisasi gagal): pemakaian ulang stream
	// yang sama akan mengonsumsi token dua kali, jadi stream diracuni
	// dan langkah berikutnya wajib gagal sebelum menyentuh state.
	broken bool
}

func (s *ggufStreamState) close() {
	if s != nil && s.kvState != nil {
		_ = s.kvState.Close()
	}
}

func (s *ggufStreamState) poison() {
	s.broken = true
	s.close()
}

// cacheLayers mengembalikan jumlah layer cache untuk Generator bila model
// inkremental, selain itu 0 (perilaku lama tanpa mirror).
func (g *GGUFGenerator) cacheLayers() int {
	if km, ok := g.model.(kvStateModel); ok {
		if layers := km.kvStateLayers(); layers > 0 {
			return layers
		}
	}
	return 0
}

// newStreamState membuat state stream baru untuk satu model+cache. Model
// inkremental merekonstruksi state dari cache ter-seed bila ada; model
// non-inkremental menolak cache ter-seed karena tidak dapat direkonstruksi
// dengan benar sebagai history.
func (g *GGUFGenerator) newStreamState(cache *generation.KVCache) (*ggufStreamState, error) {
	if km, ok := g.model.(kvStateModel); ok {
		layers := km.kvStateLayers()
		if layers <= 0 {
			return nil, fmt.Errorf("%w: incremental model reports %d layers", errs.ErrInvalidState, layers)
		}
		kvHeads, headDim := km.kvGeometry()
		state, err := stateFromGenerationCache(cache, layers, kvHeads, headDim)
		if err != nil {
			return nil, err
		}
		// State ter-seed sudah tercermin di cache sumbernya; delta mirror
		// mulai dari panjang tersebut pada mode blok.
		return &ggufStreamState{kvState: state, mirrored: state.Len()}, nil
	}
	if cacheSeeded(cache) {
		return nil, fmt.Errorf("%w: seeded generation KV cache requires an incremental KV-state model", errs.ErrUnsupportedOperation)
	}
	return &ggufStreamState{}, nil
}

// stepStream menjalankan satu langkah stream: inkremental bila state KV
// ada, full-recompute bila tidak (model non-inkremental).
func (g *GGUFGenerator) stepStream(ctx context.Context, stream *ggufStreamState, inputIDs []int64, cache *generation.KVCache) (*tensor.Tensor, *generation.KVCache, error) {
	if stream.kvState != nil {
		if stream.broken {
			return nil, nil, fmt.Errorf("%w: generation stream failed earlier and cannot be reused", errs.ErrInvalidState)
		}
		if err := g.checkStepLimits(cache, stream.kvState.Len(), int64(len(inputIDs))); err != nil {
			return nil, nil, err
		}
		km, ok := g.model.(kvStateModel)
		if !ok {
			return nil, nil, fmt.Errorf("%w: incremental stream requires a KV-state model", errs.ErrInvalidState)
		}
		logits, err := km.forwardWithKVState(ctx, inputIDs, stream.kvState)
		if err != nil {
			return nil, nil, err
		}
		normalized, err := normalizeGenerationLogits(logits)
		if err != nil {
			// State KV sudah maju oleh forward yang sukses; me-retry
			// stream yang sama akan mengonsumsi token dua kali.
			stream.poison()
			return nil, nil, err
		}
		if cache != nil {
			mirrored, err := mirrorKVStateToCache(cache, stream.kvState, stream.mirrored)
			if err != nil {
				stream.poison()
				_ = normalized.Close()
				return nil, nil, fmt.Errorf("mirror KV state to generation cache: %w", err)
			}
			stream.mirrored = mirrored
		}
		return normalized, nil, nil
	}
	prevLen := len(stream.history)
	stream.history = append(stream.history, inputIDs...)
	logits, _, err := g.forwardWithHistory(ctx, stream.history)
	if err != nil {
		stream.history = stream.history[:prevLen]
		return nil, nil, err
	}
	return logits, nil, nil
}

// checkStepLimits menegakkan kapasitas cache dan batas konteks model
// secara kumulatif terhadap panjang state saat ini.
func (g *GGUFGenerator) checkStepLimits(cache *generation.KVCache, current, add int64) error {
	if cache != nil {
		if capacity := cache.Policy().Capacity; capacity > 0 && current+add > capacity {
			return fmt.Errorf("%w: cached length %d plus input %d exceeds cache capacity %d", errs.ErrResourceExhausted, current, add, capacity)
		}
	}
	if limit := g.effectiveContextLimit(); limit > 0 && current+add > limit {
		return fmt.Errorf("%w: cached length %d plus input %d exceeds model context limit %d", errs.ErrResourceExhausted, current, add, limit)
	}
	return nil
}
