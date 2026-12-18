package generation

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

func pagedTestValue(b, token, head, dim int64, salt float64) float64 {
	return math.Sin((float64(b*97+token*13+head*5+dim)+salt)*0.41) * 0.5
}

func pagedTestKV(batch, seq, heads, headDim int64, salt float64) []float64 {
	out := make([]float64, batch*seq*heads*headDim)
	idx := 0
	for b := int64(0); b < batch; b++ {
		for token := int64(0); token < seq; token++ {
			for h := int64(0); h < heads; h++ {
				for d := int64(0); d < headDim; d++ {
					out[idx] = pagedTestValue(b, token, h, d, salt)
					idx++
				}
			}
		}
	}
	return out
}

func pagedTestQueries(batch, qHeads, qLen, headDim int64) []float64 {
	out := make([]float64, batch*qHeads*qLen*headDim)
	idx := 0
	for b := int64(0); b < batch; b++ {
		for h := int64(0); h < qHeads; h++ {
			for q := int64(0); q < qLen; q++ {
				for d := int64(0); d < headDim; d++ {
					out[idx] = pagedTestValue(b, q, h, d, 500)
					idx++
				}
			}
		}
	}
	return out
}

func pagedTestTensor(t *testing.T, values []float64, dims ...int64) *tensor.Tensor {
	t.Helper()
	value, err := tensor.From(values, dims...)
	if err != nil {
		t.Fatal(err)
	}
	// Close idempoten: aman walau cache/Range juga menutup handle ini.
	t.Cleanup(func() { _ = value.Close() })
	return value
}

func pagedTestRead(t *testing.T, value *tensor.Tensor) []float64 {
	t.Helper()
	values, err := tensor.Read[float64](value)
	if err != nil {
		t.Fatal(err)
	}
	return values
}

// pagedTestReference adalah attention kontigu naive atas K/V logis
// [batch, seq, kvHeads, headDim] untuk membandingkan BlockAttention.
func pagedTestReference(qHeads, kvHeads, headDim int, causal bool, queries, key, value []float64, batch, seq, qLen, queryStart int64) []float64 {
	out := make([]float64, batch*int64(qHeads)*qLen*int64(headDim))
	ratio := int64(qHeads / kvHeads)
	scale := 1 / math.Sqrt(float64(headDim))
	scores := make([]float64, seq)
	for b := int64(0); b < batch; b++ {
		for h := int64(0); h < int64(qHeads); h++ {
			kvHead := h / ratio
			for q := int64(0); q < qLen; q++ {
				limit := seq
				if causal {
					if pos := queryStart + q + 1; pos < limit {
						limit = pos
					}
				}
				base := ((b*int64(qHeads)+h)*qLen + q) * int64(headDim)
				maxScore := math.Inf(-1)
				for token := int64(0); token < limit; token++ {
					kBase := ((b*seq+token)*int64(kvHeads) + kvHead) * int64(headDim)
					dot := 0.0
					for d := 0; d < headDim; d++ {
						dot += queries[base+int64(d)] * key[kBase+int64(d)]
					}
					scores[token] = dot * scale
					if scores[token] > maxScore {
						maxScore = scores[token]
					}
				}
				total := 0.0
				for token := int64(0); token < limit; token++ {
					scores[token] = math.Exp(scores[token] - maxScore)
					total += scores[token]
				}
				for token := int64(0); token < limit; token++ {
					weight := scores[token] / total
					vBase := ((b*seq+token)*int64(kvHeads) + kvHead) * int64(headDim)
					for d := 0; d < headDim; d++ {
						out[base+int64(d)] += weight * value[vBase+int64(d)]
					}
				}
			}
		}
	}
	return out
}

func TestBlockAttentionMatchesMaterializedReference(t *testing.T) {
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 4, MaxBlocks: 16}, nil)
	defer alloc.Close()
	cache, err := NewKVCacheWithBlockAllocator(1, CachePolicy{}, alloc)
	if err != nil {
		t.Fatal(err)
	}
	batch, seq, kvHeads, headDim := int64(2), int64(6), int64(2), int64(3)
	keyValues := pagedTestKV(batch, seq, kvHeads, headDim, 0)
	valueValues := pagedTestKV(batch, seq, kvHeads, headDim, 900)
	if err := cache.TrySet(0, pagedTestTensor(t, keyValues, batch, seq, kvHeads, headDim), pagedTestTensor(t, valueValues, batch, seq, kvHeads, headDim)); err != nil {
		t.Fatal(err)
	}
	leasedBefore, pooledBefore, _ := alloc.TensorBlockStats()
	cfg := compute.PagedAttentionConfig{DType: dtype.Float64, QueryHeads: 4, KVHead: 2, HeadDim: 3, BlockTokens: 4, Causal: true}
	queryValues := pagedTestQueries(batch, 4, 2, headDim)
	out, err := cache.BlockAttention(context.Background(), 0, cfg, pagedTestTensor(t, queryValues, batch, 4, 2, headDim))
	if err != nil {
		t.Fatalf("BlockAttention: %v", err)
	}
	got := pagedTestRead(t, out)
	_ = out.Close()
	want := pagedTestReference(4, 2, 3, true, queryValues, keyValues, valueValues, batch, seq, 2, seq-2)
	for i := range got {
		if math.Abs(got[i]-want[i]) > 1e-12 {
			t.Fatalf("output[%d] = %v, want %v", i, got[i], want[i])
		}
	}
	// Kernel hanya meminjam blok: tidak ada lease baru, isi/panjang cache tetap.
	leasedAfter, pooledAfter, _ := alloc.TensorBlockStats()
	if leasedAfter != leasedBefore || pooledAfter != pooledBefore {
		t.Fatalf("lease berubah %d/%d -> %d/%d", leasedBefore, pooledBefore, leasedAfter, pooledAfter)
	}
	if gotLen, _ := cache.LenAt(0); gotLen != seq {
		t.Fatalf("LenAt = %d, want %d", gotLen, seq)
	}
	// Mode blok tetap mematerialisasi hanya lewat Get eksplisit; BlockAttention
	// bukan klaim dari allocator saja.
	entry := cache.Get(0)
	if entry == nil || entry.Key == nil {
		t.Fatal("Get mode blok harus mematerialisasi entry kontinu")
	}
	_ = entry.Key.Close()
	_ = entry.Value.Close()
}

func TestBlockAttentionAfterAppend(t *testing.T) {
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 4, MaxBlocks: 16}, nil)
	defer alloc.Close()
	cache, err := NewKVCacheWithBlockAllocator(1, CachePolicy{}, alloc)
	if err != nil {
		t.Fatal(err)
	}
	batch, kvHeads, headDim := int64(1), int64(1), int64(2)
	first, second := int64(5), int64(3)
	keyValues := pagedTestKV(batch, first+second, kvHeads, headDim, 0)
	valueValues := pagedTestKV(batch, first+second, kvHeads, headDim, 700)
	if err := cache.TrySet(0, pagedTestTensor(t, keyValues[:first*kvHeads*headDim], batch, first, kvHeads, headDim), pagedTestTensor(t, valueValues[:first*kvHeads*headDim], batch, first, kvHeads, headDim)); err != nil {
		t.Fatal(err)
	}
	tailStart := first * kvHeads * headDim
	if err := cache.Append(0, pagedTestTensor(t, keyValues[tailStart:], batch, second, kvHeads, headDim), pagedTestTensor(t, valueValues[tailStart:], batch, second, kvHeads, headDim)); err != nil {
		t.Fatal(err)
	}
	cfg := compute.PagedAttentionConfig{DType: dtype.Float64, QueryHeads: 2, KVHead: 1, HeadDim: 2, BlockTokens: 4, Causal: true}
	queryValues := pagedTestQueries(batch, 2, 1, headDim)
	out, err := cache.BlockAttention(context.Background(), 0, cfg, pagedTestTensor(t, queryValues, batch, 2, 1, headDim))
	if err != nil {
		t.Fatalf("BlockAttention setelah Append: %v", err)
	}
	got := pagedTestRead(t, out)
	_ = out.Close()
	total := first + second
	want := pagedTestReference(2, 1, 2, true, queryValues, keyValues, valueValues, batch, total, 1, total-1)
	for i := range got {
		if math.Abs(got[i]-want[i]) > 1e-12 {
			t.Fatalf("output[%d] = %v, want %v", i, got[i], want[i])
		}
	}
}

func TestBlockAttentionRejectsInvalidUse(t *testing.T) {
	cfg := compute.PagedAttentionConfig{DType: dtype.Float64, QueryHeads: 2, KVHead: 1, HeadDim: 2, BlockTokens: 4, Causal: true}
	queries := pagedTestTensor(t, make([]float64, 4), 1, 2, 1, 2)
	legacy := NewKVCache(1)
	if _, err := legacy.BlockAttention(context.Background(), 0, cfg, queries); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("cache legacy error = %v, want ErrInvalidState", err)
	}
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 4, MaxBlocks: 4}, nil)
	defer alloc.Close()
	cache, err := NewKVCacheWithBlockAllocator(1, CachePolicy{}, alloc)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := cache.BlockAttention(context.Background(), 0, cfg, queries); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("layer kosong error = %v, want ErrInvalidState", err)
	}
	if err := cache.TrySet(0, pagedTestTensor(t, pagedTestKV(1, 2, 1, 2, 0), 1, 2, 1, 2), pagedTestTensor(t, pagedTestKV(1, 2, 1, 2, 50), 1, 2, 1, 2)); err != nil {
		t.Fatal(err)
	}
	if _, err := cache.BlockAttention(context.Background(), 1, cfg, queries); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("layer di luar rentang error = %v, want ErrInvalidArgument", err)
	}
	wrongTokens := cfg
	wrongTokens.BlockTokens = 8
	if _, err := cache.BlockAttention(context.Background(), 0, wrongTokens, queries); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("block tokens tidak cocok error = %v, want ErrInvalidShape", err)
	}
	longQueries := pagedTestTensor(t, make([]float64, 3*4), 1, 2, 3, 2)
	if _, err := cache.BlockAttention(context.Background(), 0, cfg, longQueries); !errors.Is(err, errs.ErrInvalidShape) {
		t.Fatalf("query lebih panjang dari cache error = %v, want ErrInvalidShape", err)
	}
}

// TestBlockKVStorageBoundIsSeparateFromKernel memisahkan kualifikasi storage
// block/paged KV (allocator membatasi blok) dari kernel paged attention:
// batas fisik ditegakkan allocator sebelum kernel dipanggil.
func TestBlockKVStorageBoundIsSeparateFromKernel(t *testing.T) {
	alloc := NewKVBlockAllocator(KVBlockConfig{BlockTokens: 4, MaxBlocks: 1}, nil)
	defer alloc.Close()
	cache, err := NewKVCacheWithBlockAllocator(1, CachePolicy{}, alloc)
	if err != nil {
		t.Fatal(err)
	}
	if err := cache.TrySet(0, pagedTestTensor(t, pagedTestKV(1, 8, 1, 2, 0), 1, 8, 1, 2), pagedTestTensor(t, pagedTestKV(1, 8, 1, 2, 10), 1, 8, 1, 2)); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("TrySet melebihi MaxBlocks error = %v, want ErrResourceExhausted", err)
	}
	if leased, _, _ := alloc.TensorBlockStats(); leased != 0 {
		t.Fatalf("blok ter-lease setelah kegagalan transaksional = %d, want 0", leased)
	}
}
