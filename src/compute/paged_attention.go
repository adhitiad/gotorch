package compute

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Subset paged attention yang dideklarasikan (TASK_49 T49.9). Batas ini
// menjaga pekerjaan per invokasi bounded dan dapat diperiksa sebelum
// eksekusi; di luar subset ditolak eksplisit, bukan didekati diam-diam.
const (
	// PagedAttentionMaxHeadDim adalah head dim maksimum yang didukung.
	PagedAttentionMaxHeadDim = 1024
	// PagedAttentionMaxQueryHeads adalah jumlah query head maksimum.
	PagedAttentionMaxQueryHeads = 64
	// PagedAttentionMaxBatch adalah batch maksimum per invokasi.
	PagedAttentionMaxBatch = 64
	// PagedAttentionMaxQueryTokens adalah panjang query maksimum.
	PagedAttentionMaxQueryTokens = 4096
	// PagedAttentionMaxScoreElements membatasi total elemen skor
	// (batch * queryHeads * queryLen * sequenceLength) per invokasi.
	PagedAttentionMaxScoreElements = int64(1) << 28
	// PagedAttentionMaxKVElements membatasi total elemen K/V yang didekode
	// (batch * sequenceLength * KVHead * HeadDim) agar memori referensi
	// bounded; nilai juga membatasi buffer skor per invokasi.
	PagedAttentionMaxKVElements = int64(1) << 22
	// PagedAttentionMaxBlockTokens membatasi token per blok fisik.
	PagedAttentionMaxBlockTokens = int64(4096)
	// PagedAttentionMaxOutputElements membatasi elemen output
	// (batch * queryHeads * queryLen * headDim) sekaligus buffer decode query.
	PagedAttentionMaxOutputElements = int64(1) << 24
)

// PagedAttentionConfig mendeklarasikan bentuk dan dtype satu invokasi
// paged attention. Query head harus kelipatan KV head (GQA/MQA) dan
// queryLen mengikuti tensor query, bukan config.
type PagedAttentionConfig struct {
	DType       dtype.DType
	QueryHeads  int
	KVHead      int
	HeadDim     int
	BlockTokens int64
	Causal      bool
}

// Validate memeriksa subset dtype/bentuk paged attention.
func (c PagedAttentionConfig) Validate() error {
	if c.DType != dtype.Float32 && c.DType != dtype.Float64 {
		return fmt.Errorf("%w: paged attention dtype %s (float32/float64 only)", errs.ErrUnsupportedDType, c.DType)
	}
	if c.QueryHeads < 1 || c.QueryHeads > PagedAttentionMaxQueryHeads {
		return fmt.Errorf("%w: paged attention query heads %d outside [1,%d]", errs.ErrInvalidShape, c.QueryHeads, PagedAttentionMaxQueryHeads)
	}
	if c.KVHead < 1 || c.KVHead > c.QueryHeads || c.QueryHeads%c.KVHead != 0 {
		return fmt.Errorf("%w: paged attention KV heads %d must divide query heads %d", errs.ErrInvalidShape, c.KVHead, c.QueryHeads)
	}
	if c.HeadDim < 1 || c.HeadDim > PagedAttentionMaxHeadDim {
		return fmt.Errorf("%w: paged attention head dim %d outside [1,%d]", errs.ErrInvalidShape, c.HeadDim, PagedAttentionMaxHeadDim)
	}
	if c.BlockTokens < 1 || c.BlockTokens > PagedAttentionMaxBlockTokens {
		return fmt.Errorf("%w: paged attention block tokens %d outside [1,%d]", errs.ErrInvalidShape, c.BlockTokens, PagedAttentionMaxBlockTokens)
	}
	return nil
}

// PagedKVBlock adalah satu blok K/V contiguous berlayout
// [batch, tokensInBlock, KVHead, HeadDim] dengan tokensInBlock <= BlockTokens.
// Tensor adalah pinjaman: kernel tidak pernah menutup atau menulisnya.
type PagedKVBlock struct {
	Key   *tensor.Tensor
	Value *tensor.Tensor
}

// PagedAttentionRequest membawa operand satu invokasi. BlockTable memetakan
// indeks blok logis ke indeks fisik di Blocks (indirection yang membedakan
// paged attention dari akses kontinu). SequenceLength adalah jumlah token KV
// valid; QueryStart adalah posisi absolut token query pertama untuk mask causal.
type PagedAttentionRequest struct {
	Queries        *tensor.Tensor
	Blocks         []PagedKVBlock
	BlockTable     []int32
	SequenceLength int64
	QueryStart     int64
}

// validatePagedAttentionBounds menegakkan batas pekerjaan/memori subset
// dengan pembagian agar tidak overflow. Dipisah agar dapat diuji dengan angka
// ekstrem tanpa mengalokasikan tensor raksasa.
func validatePagedAttentionBounds(batch, queryLen int64, queryHeads, kvHeads, headDim int, seqLen int64) error {
	scoreBase := batch * int64(queryHeads) * queryLen
	if scoreBase <= 0 || seqLen > PagedAttentionMaxScoreElements/scoreBase {
		return fmt.Errorf("%w: paged attention score elements exceed limit %d", errs.ErrResourceExhausted, PagedAttentionMaxScoreElements)
	}
	kvBase := batch * int64(kvHeads) * int64(headDim)
	if kvBase <= 0 || seqLen > PagedAttentionMaxKVElements/kvBase {
		return fmt.Errorf("%w: paged attention KV elements exceed limit %d", errs.ErrResourceExhausted, PagedAttentionMaxKVElements)
	}
	outBase := batch * queryLen * int64(queryHeads)
	if outBase <= 0 || int64(headDim) > PagedAttentionMaxOutputElements/outBase {
		return fmt.Errorf("%w: paged attention output elements exceed limit %d", errs.ErrResourceExhausted, PagedAttentionMaxOutputElements)
	}
	return nil
}

// pagedAttentionShape adalah bentuk tervalidasi satu invokasi.
type pagedAttentionShape struct {
	batch     int64
	queryLen  int64
	blocks    int64
	blockSize int64
}

// validatePagedAttention memeriksa config, tensor query, block table dan blok
// fisik sekaligus. Semua batas diperiksa sebelum alokasi atau pembacaan data.
func validatePagedAttention(cfg PagedAttentionConfig, req PagedAttentionRequest) (pagedAttentionShape, error) {
	var out pagedAttentionShape
	if err := cfg.Validate(); err != nil {
		return out, err
	}
	if req.Queries == nil {
		return out, fmt.Errorf("%w: nil paged attention queries", errs.ErrInvalidArgument)
	}
	queryMeta, err := req.Queries.Metadata()
	if err != nil {
		return out, err
	}
	if queryMeta.DType() != cfg.DType || queryMeta.Layout() != tensor.LayoutContiguous {
		return out, fmt.Errorf("%w: paged attention queries dtype/layout %s/%s, want %s/contiguous", errs.ErrInvalidShape, queryMeta.DType(), queryMeta.Layout(), cfg.DType)
	}
	queryDims := queryMeta.Shape().DimsRef()
	if len(queryDims) != 4 {
		return out, fmt.Errorf("%w: paged attention queries rank %d, want 4 [batch, queryHeads, queryLen, headDim]", errs.ErrInvalidShape, len(queryDims))
	}
	batch, queryLen := queryDims[0], queryDims[2]
	if batch < 1 || batch > PagedAttentionMaxBatch {
		return out, fmt.Errorf("%w: paged attention batch %d outside [1,%d]", errs.ErrInvalidShape, batch, PagedAttentionMaxBatch)
	}
	if queryDims[1] != int64(cfg.QueryHeads) || queryDims[3] != int64(cfg.HeadDim) {
		return out, fmt.Errorf("%w: paged attention queries dims %v do not match queryHeads %d headDim %d", errs.ErrInvalidShape, queryDims, cfg.QueryHeads, cfg.HeadDim)
	}
	if queryLen < 1 || queryLen > PagedAttentionMaxQueryTokens {
		return out, fmt.Errorf("%w: paged attention query length %d outside [1,%d]", errs.ErrInvalidShape, queryLen, PagedAttentionMaxQueryTokens)
	}
	if req.SequenceLength < 1 {
		return out, fmt.Errorf("%w: paged attention sequence length %d must be positive", errs.ErrInvalidShape, req.SequenceLength)
	}
	if req.QueryStart < 0 {
		return out, fmt.Errorf("%w: paged attention query start %d must not be negative", errs.ErrInvalidArgument, req.QueryStart)
	}
	// Overflow-safe: QueryStart ekstrem (mendekati MaxInt64) membuat
	// QueryStart+queryLen melingkar ke negatif dan diam-diam melewati cek.
	// Pengurangan baru dilakukan setelah QueryStart <= SequenceLength
	// terbukti, sehingga tidak pernah negatif/melingkar.
	if cfg.Causal && (req.QueryStart > req.SequenceLength || queryLen > req.SequenceLength-req.QueryStart) {
		return out, fmt.Errorf("%w: paged attention causal query start %d plus query length %d exceeds sequence length %d", errs.ErrInvalidShape, req.QueryStart, queryLen, req.SequenceLength)
	}
	// Batas pekerjaan dan memori diperiksa dengan pembagian (bukan perkalian)
	// agar sequence length ekstrem tidak membungkus int64.
	if err := validatePagedAttentionBounds(batch, queryLen, cfg.QueryHeads, cfg.KVHead, cfg.HeadDim, req.SequenceLength); err != nil {
		return out, err
	}
	blocksNeeded := (req.SequenceLength + cfg.BlockTokens - 1) / cfg.BlockTokens
	if int64(len(req.BlockTable)) < blocksNeeded {
		return out, fmt.Errorf("%w: paged attention block table has %d entries, need %d for sequence length %d", errs.ErrInvalidShape, len(req.BlockTable), blocksNeeded, req.SequenceLength)
	}
	used := make(map[int32]struct{}, blocksNeeded)
	for logical := int64(0); logical < blocksNeeded; logical++ {
		id := req.BlockTable[logical]
		if id < 0 || int64(id) >= int64(len(req.Blocks)) {
			return out, fmt.Errorf("%w: paged attention block id %d at logical block %d outside [0,%d)", errs.ErrInvalidShape, id, logical, len(req.Blocks))
		}
		used[id] = struct{}{}
	}
	// Setiap blok terpakai harus cukup panjang untuk seluruh posisi logisnya;
	// blok ekor boleh parsial (bd[1] <= BlockTokens) tetapi tidak boleh kurang.
	for id := range used {
		block := req.Blocks[id]
		if block.Key == nil || block.Value == nil {
			return out, fmt.Errorf("%w: paged attention block %d has nil key/value", errs.ErrInvalidArgument, id)
		}
		blockSize := int64(0)
		for _, value := range []*tensor.Tensor{block.Key, block.Value} {
			meta, err := value.Metadata()
			if err != nil {
				return out, fmt.Errorf("paged attention block %d: %w", id, err)
			}
			if meta.DType() != cfg.DType || meta.Layout() != tensor.LayoutContiguous {
				return out, fmt.Errorf("%w: paged attention block %d dtype/layout %s/%s, want %s/contiguous", errs.ErrInvalidShape, id, meta.DType(), meta.Layout(), cfg.DType)
			}
			dims := meta.Shape().DimsRef()
			if len(dims) != 4 || dims[0] != batch || dims[2] != int64(cfg.KVHead) || dims[3] != int64(cfg.HeadDim) {
				return out, fmt.Errorf("%w: paged attention block %d dims %v, want [%d, tokens<=%d, %d, %d]", errs.ErrInvalidShape, id, dims, batch, cfg.BlockTokens, cfg.KVHead, cfg.HeadDim)
			}
			if dims[1] < 1 || dims[1] > cfg.BlockTokens {
				return out, fmt.Errorf("%w: paged attention block %d tokens %d outside [1,%d]", errs.ErrInvalidShape, id, dims[1], cfg.BlockTokens)
			}
			if blockSize == 0 {
				blockSize = dims[1]
			} else if blockSize != dims[1] {
				return out, fmt.Errorf("%w: paged attention block %d key/value token counts differ", errs.ErrInvalidShape, id)
			}
		}
	}
	// Cek kecukupan panjang blok untuk setiap posisi logis terpakai.
	for logical := int64(0); logical < blocksNeeded; logical++ {
		id := req.BlockTable[logical]
		meta, err := req.Blocks[id].Key.Metadata()
		if err != nil {
			return out, err
		}
		available := meta.Shape().DimsRef()[1]
		need := req.SequenceLength - logical*cfg.BlockTokens
		if need > cfg.BlockTokens {
			need = cfg.BlockTokens
		}
		if available < need {
			return out, fmt.Errorf("%w: paged attention block %d has %d tokens, need %d", errs.ErrInvalidShape, id, available, need)
		}
	}
	out = pagedAttentionShape{batch: batch, queryLen: queryLen, blocks: blocksNeeded, blockSize: cfg.BlockTokens}
	return out, nil
}
