package compute

import (
	"context"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
)

// benchPagedSetup membangun K/V logis [batch, seq, kvHeads, headDim] dalam blok
// fisik (blockTokens), plus blok terdekode kontinu untuk pembanding.
func benchPagedSetup(b *testing.B, cfg PagedAttentionConfig, batch, seq, qLen int64) (PagedAttentionRequest, []float64, []float64) {
	b.Helper()
	kvHeads, headDim := int64(cfg.KVHead), int64(cfg.HeadDim)
	physical := make([]int32, (seq+cfg.BlockTokens-1)/cfg.BlockTokens)
	for i := range physical {
		physical[i] = int32(i)
	}
	blocks, table := pagedFixture(b, cfg.DType, batch, seq, kvHeads, headDim, cfg.BlockTokens, physical)
	key := make([]float64, batch*seq*kvHeads*headDim)
	value := make([]float64, batch*seq*kvHeads*headDim)
	idx := 0
	for bb := int64(0); bb < batch; bb++ {
		for token := int64(0); token < seq; token++ {
			for h := int64(0); h < kvHeads; h++ {
				for d := int64(0); d < headDim; d++ {
					key[idx] = pagedFixtureValue(bb, token, h, d, 0)
					value[idx] = pagedFixtureValue(bb, token, h, d, 1000)
					idx++
				}
			}
		}
	}
	queryValues := logicalQueryValues(batch, int64(cfg.QueryHeads), qLen, headDim)
	queries := mustPagedTensor(b, cfg.DType, queryValues, batch, int64(cfg.QueryHeads), qLen, headDim)
	queryStart := seq - qLen
	return PagedAttentionRequest{Queries: queries, Blocks: blocks, BlockTable: table, SequenceLength: seq, QueryStart: queryStart}, key, value
}

// benchContiguousAttention adalah referensi kontigu untuk pembanding: K/V
// sudah termaterialisasi penuh di memori.
func benchContiguousAttention(cfg PagedAttentionConfig, queries, key, value []float64, batch, qLen, seq, queryStart int64) []float64 {
	headDim := int64(cfg.HeadDim)
	kvHeads := int64(cfg.KVHead)
	ratio := int64(cfg.QueryHeads) / kvHeads
	scale := 1 / math.Sqrt(float64(cfg.HeadDim))
	out := make([]float64, int(batch)*cfg.QueryHeads*int(qLen)*int(headDim))
	scores := make([]float64, seq)
	for bb := int64(0); bb < batch; bb++ {
		for h := int64(0); h < int64(cfg.QueryHeads); h++ {
			kvHead := h / ratio
			for q := int64(0); q < qLen; q++ {
				limit := seq
				if cfg.Causal {
					if pos := queryStart + q + 1; pos < limit {
						limit = pos
					}
				}
				base := ((bb*int64(cfg.QueryHeads)+h)*qLen + q) * headDim
				for token := int64(0); token < limit; token++ {
					kBase := ((bb*seq+token)*kvHeads + kvHead) * headDim
					dot := 0.0
					for d := int64(0); d < headDim; d++ {
						dot += queries[base+d] * key[kBase+d]
					}
					scores[token] = dot * scale
				}
				total := 0.0
				for token := int64(0); token < limit; token++ {
					scores[token] = math.Exp(scores[token])
					total += scores[token]
				}
				for token := int64(0); token < limit; token++ {
					weight := scores[token] / total
					vBase := ((bb*seq+token)*kvHeads + kvHead) * headDim
					for d := int64(0); d < headDim; d++ {
						out[base+d] += weight * value[vBase+d]
					}
				}
			}
		}
	}
	return out
}

// BenchmarkPagedAttentionVsContiguous memisahkan decode (qLen=1) dan prefill
// (qLen=seq) dengan pekerjaan matematis identik; selisih paged vs kontinu
// adalah biaya indirection blok, bukan biaya attention.
func BenchmarkPagedAttentionVsContiguous(b *testing.B) {
	cfg := PagedAttentionConfig{DType: dtype.Float64, QueryHeads: 8, KVHead: 2, HeadDim: 64, BlockTokens: 16, Causal: true}
	ctx := context.Background()
	for _, tc := range []struct {
		name string
		seq  int64
		qLen int64
	}{
		{"decode/seq=64", 64, 1},
		{"decode/seq=256", 256, 1},
		{"decode/seq=1024", 1024, 1},
		{"prefill/seq=64", 64, 64},
		{"prefill/seq=256", 256, 256},
	} {
		b.Run(tc.name, func(b *testing.B) {
			req, key, value := benchPagedSetup(b, cfg, 1, tc.seq, tc.qLen)
			queryValues := logicalQueryValues(1, int64(cfg.QueryHeads), tc.qLen, int64(cfg.HeadDim))
			b.Run("paged", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					out, err := PagedAttention(ctx, cfg, req)
					if err != nil {
						b.Fatal(err)
					}
					_ = out.Close()
				}
			})
			b.Run("contiguous", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					_ = benchContiguousAttention(cfg, queryValues, key, value, 1, tc.qLen, tc.seq, req.QueryStart)
				}
			})
		})
	}
}
