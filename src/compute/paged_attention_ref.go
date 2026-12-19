package compute

import (
	"context"
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// decodedPagedBlock adalah blok K/V yang didekode sekali per invokasi ke
// []float64. Cache dibatasi jumlah blok terpakai dan total elemen KV.
type decodedPagedBlock struct {
	key    []float64
	value  []float64
	tokens int64
}

// PagedAttention menghitung attention satu invokasi langsung dari blok K/V
// melalui BlockTable, tanpa mematerialisasi K/V kontinu. Ini kernel referensi
// Pure Go untuk subset yang dideklarasikan PagedAttentionConfig; dtype input
// float32/float64, akumulasi float64, pembulatan akhir ke dtype config.
// Tensor blok adalah pinjaman dan tidak pernah ditutup atau ditulis.
func PagedAttention(ctx context.Context, cfg PagedAttentionConfig, req PagedAttentionRequest) (*tensor.Tensor, error) {
	if nilInterface(ctx) {
		return nil, errs.ErrInvalidArgument
	}
	sh, err := validatePagedAttention(cfg, req)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	queries, err := pagedTensorValues(req.Queries, cfg.DType)
	if err != nil {
		return nil, err
	}
	headRatio := int64(cfg.QueryHeads / cfg.KVHead)
	headDim := int64(cfg.HeadDim)
	kvHeads := int64(cfg.KVHead)
	scale := 1 / math.Sqrt(float64(cfg.HeadDim))
	out := make([]float64, int(sh.batch)*cfg.QueryHeads*int(sh.queryLen)*cfg.HeadDim)
	scores := make([]float64, req.SequenceLength)
	cache := make(map[int32]*decodedPagedBlock)
	decode := func(id int32) (*decodedPagedBlock, error) {
		if block, ok := cache[id]; ok {
			return block, nil
		}
		keyValues, err := pagedTensorValues(req.Blocks[id].Key, cfg.DType)
		if err != nil {
			return nil, err
		}
		valueValues, err := pagedTensorValues(req.Blocks[id].Value, cfg.DType)
		if err != nil {
			return nil, err
		}
		meta, err := req.Blocks[id].Key.Metadata()
		if err != nil {
			return nil, err
		}
		block := &decodedPagedBlock{key: keyValues, value: valueValues, tokens: meta.Shape().DimsRef()[1]}
		cache[id] = block
		return block, nil
	}
	for b := int64(0); b < sh.batch; b++ {
		for h := int64(0); h < int64(cfg.QueryHeads); h++ {
			kvHead := h / headRatio
			for q := int64(0); q < sh.queryLen; q++ {
				if err := ctx.Err(); err != nil {
					return nil, err
				}
				limit := req.SequenceLength
				if cfg.Causal {
					// validatePagedAttention sudah menjamin QueryStart+queryLen <=
					// SequenceLength tanpa melingkar, sehingga pos di bawah tidak
					// pernah overflow.
					if pos := req.QueryStart + q + 1; pos < limit {
						limit = pos
					}
				}
				base := ((b*int64(cfg.QueryHeads)+h)*sh.queryLen + q) * headDim
				maxScore := math.Inf(-1)
				for t := int64(0); t < limit; t++ {
					logical, slot := t/cfg.BlockTokens, t%cfg.BlockTokens
					if slot == 0 {
						if err := ctx.Err(); err != nil {
							return nil, err
						}
					}
					block, err := decode(req.BlockTable[logical])
					if err != nil {
						return nil, err
					}
					kBase := ((b*block.tokens + slot) * kvHeads * headDim) + kvHead*headDim
					dot := 0.0
					for d := int64(0); d < headDim; d++ {
						dot += queries[base+d] * block.key[kBase+d]
					}
					score := dot * scale
					scores[t] = score
					if score > maxScore {
						maxScore = score
					}
				}
				total := 0.0
				for t := int64(0); t < limit; t++ {
					weighted := math.Exp(scores[t] - maxScore)
					scores[t] = weighted
					total += weighted
				}
				if math.IsNaN(total) || math.IsInf(total, 0) || total <= 0 {
					return nil, fmt.Errorf("%w: paged attention softmax normalization is %v", errs.ErrInvalidState, total)
				}
				for t := int64(0); t < limit; t++ {
					weight := scores[t] / total
					logical, slot := t/cfg.BlockTokens, t%cfg.BlockTokens
					block := cache[req.BlockTable[logical]]
					vBase := ((b*block.tokens + slot) * kvHeads * headDim) + kvHead*headDim
					for d := int64(0); d < headDim; d++ {
						out[base+d] += weight * block.value[vBase+d]
					}
				}
			}
		}
	}
	return pagedTensorFromValues(cfg.DType, out, sh.batch, int64(cfg.QueryHeads), sh.queryLen, headDim)
}

// pagedTensorValues membaca tensor contiguous menjadi []float64 sesuai dtype.
func pagedTensorValues(value *tensor.Tensor, elementType dtype.DType) ([]float64, error) {
	switch elementType {
	case dtype.Float32:
		items, err := tensor.Read[float32](value)
		if err != nil {
			return nil, err
		}
		result := make([]float64, len(items))
		for i, item := range items {
			result[i] = float64(item)
		}
		return result, nil
	case dtype.Float64:
		return tensor.Read[float64](value)
	default:
		return nil, fmt.Errorf("%w: paged attention dtype %s", errs.ErrUnsupportedDType, elementType)
	}
}

// pagedTensorFromValues membangun tensor output milik pemanggil.
func pagedTensorFromValues(elementType dtype.DType, values []float64, dims ...int64) (*tensor.Tensor, error) {
	if elementType == dtype.Float32 {
		converted := make([]float32, len(values))
		for i, value := range values {
			converted[i] = float32(value)
		}
		return tensor.From(converted, dims...)
	}
	return tensor.From(values, dims...)
}
