package compute

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func pagedFixtureValue(b, token, head, dim int64, salt float64) float64 {
	x := float64(b*131+token*17+head*7+dim) + salt
	return math.Sin(x*0.37) * 0.5
}

// pagedFixture membangun blok fisik (urutan fisik acak-deterministik) dari
// data logis K/V [batch, sequence, kvHead, headDim], plus block table logis.
func pagedFixture(t testing.TB, dt dtype.DType, batch, sequence, kvHeads, headDim, blockTokens int64, physical []int32) ([]PagedKVBlock, []int32) {
	t.Helper()
	logicalBlocks := (sequence + blockTokens - 1) / blockTokens
	if int64(len(physical)) < logicalBlocks {
		t.Fatalf("physical blocks %d < logical %d", len(physical), logicalBlocks)
	}
	blocks := make([]PagedKVBlock, len(physical))
	table := make([]int32, logicalBlocks)
	for logical := int64(0); logical < logicalBlocks; logical++ {
		id := physical[logical]
		table[logical] = id
		tokens := sequence - logical*blockTokens
		if tokens > blockTokens {
			tokens = blockTokens
		}
		key := make([]float64, batch*tokens*kvHeads*headDim)
		value := make([]float64, batch*tokens*kvHeads*headDim)
		for b := int64(0); b < batch; b++ {
			for slot := int64(0); slot < tokens; slot++ {
				token := logical*blockTokens + slot
				for h := int64(0); h < kvHeads; h++ {
					for d := int64(0); d < headDim; d++ {
						idx := ((b*tokens+slot)*kvHeads+h)*headDim + d
						key[idx] = pagedFixtureValue(b, token, h, d, 0)
						value[idx] = pagedFixtureValue(b, token, h, d, 1000)
					}
				}
			}
		}
		keyTensor := mustPagedTensor(t, dt, key, batch, tokens, kvHeads, headDim)
		valueTensor := mustPagedTensor(t, dt, value, batch, tokens, kvHeads, headDim)
		blocks[id] = PagedKVBlock{Key: keyTensor, Value: valueTensor}
	}
	return blocks, table
}

func mustPagedTensor(t testing.TB, dt dtype.DType, values []float64, dims ...int64) *tensor.Tensor {
	t.Helper()
	value, err := pagedValuesToTensor(dt, values, dims...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = value.Close() })
	return value
}

func pagedValuesToTensor(dt dtype.DType, values []float64, dims ...int64) (*tensor.Tensor, error) {
	if dt == dtype.Float32 {
		converted := make([]float32, len(values))
		for i, v := range values {
			converted[i] = float32(v)
		}
		return tensor.From(converted, dims...)
	}
	return tensor.From(values, dims...)
}

// naivePagedAttention adalah referensi kontigu di dalam test: K/V logis
// [batch, seq, kvHead, headDim] tanpa indirection blok.
func naivePagedAttention(cfg PagedAttentionConfig, queries, key, value []float64, batch, qLen, seqLen int64, queryStart int64) []float64 {
	headDim := int64(cfg.HeadDim)
	kvHeads := int64(cfg.KVHead)
	headRatio := int64(cfg.QueryHeads) / kvHeads
	scale := 1 / math.Sqrt(float64(cfg.HeadDim))
	out := make([]float64, int(batch)*cfg.QueryHeads*int(qLen)*int(headDim))
	scores := make([]float64, seqLen)
	for b := int64(0); b < batch; b++ {
		for h := int64(0); h < int64(cfg.QueryHeads); h++ {
			kvHead := h / headRatio
			for q := int64(0); q < qLen; q++ {
				limit := seqLen
				if cfg.Causal {
					if pos := queryStart + q + 1; pos < limit {
						limit = pos
					}
				}
				base := ((b*int64(cfg.QueryHeads)+h)*qLen + q) * headDim
				maxScore := math.Inf(-1)
				for token := int64(0); token < limit; token++ {
					kBase := ((b*seqLen+token)*kvHeads + kvHead) * headDim
					dot := 0.0
					for d := int64(0); d < headDim; d++ {
						dot += queries[base+d] * key[kBase+d]
					}
					score := dot * scale
					scores[token] = score
					if score > maxScore {
						maxScore = score
					}
				}
				total := 0.0
				for token := int64(0); token < limit; token++ {
					scores[token] = math.Exp(scores[token] - maxScore)
					total += scores[token]
				}
				for token := int64(0); token < limit; token++ {
					weight := scores[token] / total
					vBase := ((b*seqLen+token)*kvHeads + kvHead) * headDim
					for d := int64(0); d < headDim; d++ {
						out[base+d] += weight * value[vBase+d]
					}
				}
			}
		}
	}
	return out
}

func logicalPagedKV(batch, sequence, kvHeads, headDim int64, salt float64) []float64 {
	values := make([]float64, batch*sequence*kvHeads*headDim)
	idx := 0
	for b := int64(0); b < batch; b++ {
		for token := int64(0); token < sequence; token++ {
			for h := int64(0); h < kvHeads; h++ {
				for d := int64(0); d < headDim; d++ {
					values[idx] = pagedFixtureValue(b, token, h, d, salt)
					idx++
				}
			}
		}
	}
	return values
}

func logicalQueryValues(batch, qHeads, qLen, headDim int64) []float64 {
	values := make([]float64, batch*qHeads*qLen*headDim)
	idx := 0
	for b := int64(0); b < batch; b++ {
		for h := int64(0); h < qHeads; h++ {
			for q := int64(0); q < qLen; q++ {
				for d := int64(0); d < headDim; d++ {
					values[idx] = pagedFixtureValue(b, q, h, d, 2000)
					idx++
				}
			}
		}
	}
	return values
}

func runPagedCase(t *testing.T, cfg PagedAttentionConfig, batch, sequence, qLen, queryStart int64, physical []int32) {
	t.Helper()
	kvHeads := int64(cfg.KVHead)
	headDim := int64(cfg.HeadDim)
	blocks, table := pagedFixture(t, cfg.DType, batch, sequence, kvHeads, headDim, cfg.BlockTokens, physical)
	queryValues := logicalQueryValues(batch, int64(cfg.QueryHeads), qLen, headDim)
	queries := mustPagedTensorQuery(t, cfg.DType, queryValues, batch, int64(cfg.QueryHeads), qLen, headDim)
	out, err := PagedAttention(context.Background(), cfg, PagedAttentionRequest{
		Queries: queries, Blocks: blocks, BlockTable: table,
		SequenceLength: sequence, QueryStart: queryStart,
	})
	if err != nil {
		t.Fatalf("PagedAttention: %v", err)
	}
	defer out.Close()
	got, err := pagedTensorValues(out, cfg.DType)
	if err != nil {
		t.Fatal(err)
	}
	want := naivePagedAttention(cfg, queryValues,
		logicalPagedKV(batch, sequence, kvHeads, headDim, 0),
		logicalPagedKV(batch, sequence, kvHeads, headDim, 1000),
		batch, qLen, sequence, queryStart)
	tolerance := 1e-12
	if cfg.DType == dtype.Float32 {
		tolerance = 1e-5
	}
	if len(got) != len(want) {
		t.Fatalf("output length %d, want %d", len(got), len(want))
	}
	for i := range got {
		if math.Abs(got[i]-want[i]) > tolerance {
			t.Fatalf("output[%d] = %v, want %v (tolerance %v)", i, got[i], want[i], tolerance)
		}
	}
}

func TestPagedAttentionMatchesContiguousReference(t *testing.T) {
	cases := []struct {
		name     string
		cfg      PagedAttentionConfig
		batch    int64
		sequence int64
		qLen     int64
		queryPos int64
		physical []int32
	}{
		{"decode-gqa-f32-tail-partial", PagedAttentionConfig{DType: dtype.Float32, QueryHeads: 4, KVHead: 2, HeadDim: 8, BlockTokens: 4, Causal: true}, 1, 10, 1, 9, []int32{2, 0, 1}},
		{"prefill-gqa-f64", PagedAttentionConfig{DType: dtype.Float64, QueryHeads: 4, KVHead: 2, HeadDim: 8, BlockTokens: 4, Causal: true}, 1, 5, 5, 0, []int32{1, 0}},
		{"mha-noncausal-f32", PagedAttentionConfig{DType: dtype.Float32, QueryHeads: 2, KVHead: 2, HeadDim: 4, BlockTokens: 3, Causal: false}, 2, 7, 2, 3, []int32{1, 2, 0}},
		{"mqa-batch-f64", PagedAttentionConfig{DType: dtype.Float64, QueryHeads: 3, KVHead: 1, HeadDim: 5, BlockTokens: 2, Causal: true}, 2, 6, 2, 4, []int32{2, 0, 1}},
		{"decode-exact-block-boundary", PagedAttentionConfig{DType: dtype.Float64, QueryHeads: 2, KVHead: 1, HeadDim: 3, BlockTokens: 4, Causal: true}, 1, 8, 1, 7, []int32{0, 1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) { runPagedCase(t, tc.cfg, tc.batch, tc.sequence, tc.qLen, tc.queryPos, tc.physical) })
	}
}

func mustPagedTensorQuery(t *testing.T, dt dtype.DType, values []float64, dims ...int64) *tensor.Tensor {
	t.Helper()
	value, err := pagedValuesToTensor(dt, values, dims...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = value.Close() })
	return value
}

func TestPagedAttentionRejectsInvalidRequests(t *testing.T) {
	cfg := PagedAttentionConfig{DType: dtype.Float32, QueryHeads: 2, KVHead: 1, HeadDim: 4, BlockTokens: 4, Causal: true}
	blocks, table := pagedFixture(t, cfg.DType, 1, 8, 1, 4, 4, []int32{0, 1})
	queries := mustPagedTensorQuery(t, cfg.DType, make([]float64, 2*4), 1, 2, 1, 4)
	valid := PagedAttentionRequest{Queries: queries, Blocks: blocks, BlockTable: table, SequenceLength: 8, QueryStart: 7}
	if _, err := PagedAttention(context.Background(), cfg, valid); err != nil {
		t.Fatalf("valid request rejected: %v", err)
	}
	mutations := []struct {
		name string
		cfg  PagedAttentionConfig
		req  func(PagedAttentionRequest) PagedAttentionRequest
		want error
	}{
		{"short-block-table", cfg, func(r PagedAttentionRequest) PagedAttentionRequest { r.BlockTable = r.BlockTable[:1]; return r }, errs.ErrInvalidShape},
		{"block-id-out-of-range", cfg, func(r PagedAttentionRequest) PagedAttentionRequest { r.BlockTable = []int32{0, 9}; return r }, errs.ErrInvalidShape},
		{"negative-block-id", cfg, func(r PagedAttentionRequest) PagedAttentionRequest { r.BlockTable = []int32{0, -1}; return r }, errs.ErrInvalidShape},
		{"sequence-zero", cfg, func(r PagedAttentionRequest) PagedAttentionRequest { r.SequenceLength = 0; return r }, errs.ErrInvalidShape},
		{"negative-query-start", cfg, func(r PagedAttentionRequest) PagedAttentionRequest { r.QueryStart = -1; return r }, errs.ErrInvalidArgument},
		{"causal-query-beyond-sequence", cfg, func(r PagedAttentionRequest) PagedAttentionRequest { r.QueryStart = 8; return r }, errs.ErrInvalidShape},
		// QueryStart = MaxInt64 membuat QueryStart+queryLen melingkar ke
		// negatif pada bentuk cek lama, mem-bypass validasi causal dan
		// menghasilkan ErrInvalidState membingungkan dari kernel alih-alih
		// penolakan validasi yang bersih (bug-hunt 2026-12-20).
		{"causal-query-start-overflow", cfg, func(r PagedAttentionRequest) PagedAttentionRequest { r.QueryStart = math.MaxInt64; return r }, errs.ErrInvalidShape},
		{"nil-queries", cfg, func(r PagedAttentionRequest) PagedAttentionRequest { r.Queries = nil; return r }, errs.ErrInvalidArgument},
		{"head-mismatch", func() PagedAttentionConfig { c := cfg; c.KVHead = 3; return c }(), func(r PagedAttentionRequest) PagedAttentionRequest { return r }, errs.ErrInvalidShape},
		{"dtype-not-supported", func() PagedAttentionConfig { c := cfg; c.DType = dtype.Int32; return c }(), func(r PagedAttentionRequest) PagedAttentionRequest { return r }, errs.ErrUnsupportedDType},
		{"block-tokens-zero", func() PagedAttentionConfig { c := cfg; c.BlockTokens = 0; return c }(), func(r PagedAttentionRequest) PagedAttentionRequest { return r }, errs.ErrInvalidShape},
	}
	for _, tc := range mutations {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := PagedAttention(context.Background(), tc.cfg, tc.req(valid)); !errors.Is(err, tc.want) {
				t.Fatalf("error = %v, want %v", err, tc.want)
			}
		})
	}
}

func TestPagedAttentionCancellation(t *testing.T) {
	cfg := PagedAttentionConfig{DType: dtype.Float64, QueryHeads: 2, KVHead: 1, HeadDim: 4, BlockTokens: 4, Causal: true}
	blocks, table := pagedFixture(t, cfg.DType, 1, 8, 1, 4, 4, []int32{0, 1})
	queries := mustPagedTensorQuery(t, cfg.DType, make([]float64, 8), 1, 2, 1, 4)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := PagedAttention(ctx, cfg, PagedAttentionRequest{Queries: queries, Blocks: blocks, BlockTable: table, SequenceLength: 8, QueryStart: 7}); !errors.Is(err, context.Canceled) {
		t.Fatalf("error = %v, want context.Canceled", err)
	}
}

// TestPagedAttentionBounds membuktikan batas subset ditegakkan tanpa overflow
// untuk angka ekstrem (tanpa alokasi tensor raksasa).
func TestPagedAttentionBounds(t *testing.T) {
	if err := validatePagedAttentionBounds(1, 1, 1, 1, 1, 1); err != nil {
		t.Fatalf("subset minimal ditolak: %v", err)
	}
	cases := []struct {
		name                     string
		batch, qLen              int64
		qHeads, kvHeads, headDim int
		seq                      int64
	}{
		{"score-limit", 1, 1, 1, 1, 1, PagedAttentionMaxScoreElements + 1},
		{"score-limit-maxint", 1, 1, 1, 1, 1, math.MaxInt64},
		{"kv-limit", 1, 1, 1, 1, 1, PagedAttentionMaxKVElements + 1},
		{"output-limit", 1, PagedAttentionMaxOutputElements, 2, 1, 1, 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := validatePagedAttentionBounds(tc.batch, tc.qLen, tc.qHeads, tc.kvHeads, tc.headDim, tc.seq); !errors.Is(err, errs.ErrResourceExhausted) {
				t.Fatalf("error = %v, want ErrResourceExhausted", err)
			}
		})
	}
}
