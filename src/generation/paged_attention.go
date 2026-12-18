package generation

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// BlockAttention menjalankan attention terbatas langsung atas blok KV satu
// layer cache mode blok (T30.2), tanpa mematerialisasi K/V kontinu seperti
// KVCache.Get. Ini jalur paged-attention eksplisit: block table memetakan
// indeks blok logis ke blok fisik yang dipinjam allocator, dan kernel membaca
// blok melalui indirection itu (compute.PagedAttention).
//
// Subset dideklarasikan oleh compute.PagedAttentionConfig (float32/float64,
// GQA/MQA, causal atau penuh, blok [batch, tokens, KVHead, HeadDim]).
// Queries berlayout [batch, queryHeads, queryLen, headDim]. Pada mode causal
// query dianggap token terbaru, jadi QueryStart = seqLen-queryLen; cache harus
// sudah berisi token-token sebelumnya (mis. setelah Append langkah ini).
//
// Kepemilikan: tensor queries dan blok cache adalah pinjaman; hasil milik
// pemanggil dan wajib ditutup. Tidak ada lease blok baru atau perubahan isi
// cache selama panggilan; pemanggil tidak boleh memutasi cache secara
// konkuren selama kernel berjalan.
func (c *KVCache) BlockAttention(ctx context.Context, layer int, cfg compute.PagedAttentionConfig, queries *tensor.Tensor) (*tensor.Tensor, error) {
	if c == nil || c.blockAlloc == nil {
		return nil, fmt.Errorf("%w: BlockAttention requires a block-mode KV cache", errs.ErrInvalidState)
	}
	if cfg.BlockTokens != c.blockAlloc.cfg.BlockTokens {
		return nil, fmt.Errorf("%w: attention block tokens %d differ from cache block tokens %d", errs.ErrInvalidShape, cfg.BlockTokens, c.blockAlloc.cfg.BlockTokens)
	}
	if layer < 0 || layer >= len(c.blockLayers) {
		return nil, fmt.Errorf("%w: cache layer %d out of range [0,%d)", errs.ErrInvalidArgument, layer, len(c.blockLayers))
	}
	source := c.blockLayers[layer]
	if source == nil || source.seqLen == 0 {
		return nil, fmt.Errorf("%w: cache layer %d has no KV data", errs.ErrInvalidState, layer)
	}
	if len(source.keys) != len(source.values) {
		return nil, fmt.Errorf("%w: cache layer %d key/value block count differs", errs.ErrInvalidState, layer)
	}
	if len(source.keys) > math.MaxInt32 {
		return nil, fmt.Errorf("%w: cache layer %d block count %d exceeds block-table index range", errs.ErrResourceExhausted, layer, len(source.keys))
	}
	queryStart := int64(0)
	if cfg.Causal {
		if queries == nil {
			return nil, fmt.Errorf("%w: nil attention queries", errs.ErrInvalidArgument)
		}
		meta, err := queries.Metadata()
		if err != nil {
			return nil, err
		}
		dims := meta.Shape().DimsRef()
		if len(dims) != 4 {
			return nil, fmt.Errorf("%w: attention queries rank %d, want 4 [batch, queryHeads, queryLen, headDim]", errs.ErrInvalidShape, len(dims))
		}
		if dims[2] > source.seqLen {
			return nil, fmt.Errorf("%w: query length %d exceeds cached sequence length %d", errs.ErrInvalidShape, dims[2], source.seqLen)
		}
		queryStart = source.seqLen - dims[2]
	}
	blocks := make([]compute.PagedKVBlock, len(source.keys))
	table := make([]int32, len(source.keys))
	for i := range source.keys {
		blocks[i] = compute.PagedKVBlock{Key: source.keys[i].Tensor(), Value: source.values[i].Tensor()}
		table[i] = int32(i)
	}
	return compute.PagedAttention(ctx, cfg, compute.PagedAttentionRequest{
		Queries:        queries,
		Blocks:         blocks,
		BlockTable:     table,
		SequenceLength: source.seqLen,
		QueryStart:     queryStart,
	})
}
