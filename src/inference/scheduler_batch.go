package inference

import "fmt"

import "github.com/adhitiad/gotorch/src/errs"

// ContinuousBatchConfig mengatur continuous batching opsional pada
// RequestScheduler. Batch hanya berisi request yang CompatibilityKey-nya
// sama persis. ExecuteConcurrent menjalankan anggota batch secara
// bersamaan pada goroutine terpisah (stream inkremental independen per
// request); tanpa itu anggota batch dieksekusi sekuensial oleh satu
// worker. Tidak ada kernel batched/padded: setiap request tetap
// mengeksekusi forward batch-efektif-1 miliknya sendiri.
// ChunkPrefillTokens membatasi total token prefill satu batch pada
// grouping scheduler (cap tambahan di samping MaxBatchTokens); chunking
// fisik token per request dilakukan generation.Generator.PrefillChunkSize.
type ContinuousBatchConfig struct {
	Enabled            bool
	MaxBatchSize       int
	MaxBatchTokens     int
	ChunkPrefillTokens int
	// ExecuteConcurrent mengeksekusi anggota batch secara bersamaan
	// (dibatasi ukuran batch). Nol/false berarti sekuensial per worker.
	ExecuteConcurrent bool
}

func (c ContinuousBatchConfig) Validate() error {
	if c.MaxBatchSize < 0 || c.MaxBatchTokens < 0 || c.ChunkPrefillTokens < 0 {
		return fmt.Errorf("%w: batch limits must not be negative", errs.ErrInvalidArgument)
	}
	return nil
}

// ChunkPrefill membagi prompt menjadi chunk bounded agar prefill panjang tidak memonopoli eksekutor.
func ChunkPrefill(promptTokens []int64, chunkSize int) [][]int64 {
	if chunkSize <= 0 || len(promptTokens) <= chunkSize {
		out := make([]int64, len(promptTokens))
		copy(out, promptTokens)
		return [][]int64{out}
	}
	var chunks [][]int64
	for i := 0; i < len(promptTokens); i += chunkSize {
		end := i + chunkSize
		if end > len(promptTokens) {
			end = len(promptTokens)
		}
		chunk := make([]int64, end-i)
		copy(chunk, promptTokens[i:end])
		chunks = append(chunks, chunk)
	}
	return chunks
}

// BatchDecision adalah hasil pembentukan batch.
type BatchDecision struct {
	Key      CompatibilityKey
	Requests []*scheduledRequest
	Tokens   int
}

// CollectBatch memilih request kompatibel pertama yang muat batas batch.
// Ini path sederhana; continuous batching nyata butuh engine eksekusi yang mendukung batch.
func CollectBatch(queue []*scheduledRequest, cfg ContinuousBatchConfig, keyFn func(RequestMeta) CompatibilityKey) (BatchDecision, []*scheduledRequest) {
	if len(queue) == 0 || !cfg.Enabled {
		if len(queue) == 0 {
			return BatchDecision{}, nil
		}
		return BatchDecision{Key: keyFn(queue[0].meta), Requests: []*scheduledRequest{queue[0]}, Tokens: queue[0].meta.Cost.TotalTokens}, queue[1:]
	}
	var key CompatibilityKey
	var picked []*scheduledRequest
	var rest []*scheduledRequest
	tokens := 0
	for i, req := range queue {
		if req == nil {
			continue
		}
		k := keyFn(req.meta)
		if len(picked) == 0 {
			key = k
		}
		if !CompatibleForBatch(key, k) {
			rest = append(rest, queue[i])
			continue
		}
		nextTokens := tokens + req.meta.Cost.TotalTokens
		if cfg.MaxBatchSize > 0 && len(picked) >= cfg.MaxBatchSize {
			rest = append(rest, queue[i])
			continue
		}
		if cfg.MaxBatchTokens > 0 && len(picked) > 0 && nextTokens > cfg.MaxBatchTokens {
			rest = append(rest, queue[i])
			continue
		}
		picked = append(picked, req)
		tokens = nextTokens
	}
	return BatchDecision{Key: key, Requests: picked, Tokens: tokens}, rest
}

// RunBatchSequential menjalankan batch secara berurutan sebagai fallback aman.
// Ini mempertahankan ordering per-request dan cancellation, tetapi bukan
// continuous batching paralel pada kernel eksekusi.
func RunBatchSequential(ctx interface{ Err() error }, reqs []*scheduledRequest, run func(*scheduledRequest)) {
	for _, req := range reqs {
		if req == nil {
			continue
		}
		if req.ctx != nil && req.ctx.Err() != nil {
			select {
			case req.result <- &Result{ID: req.id, Err: req.ctx.Err()}:
			default:
			}
			continue
		}
		if ctx != nil && ctx.Err() != nil {
			select {
			case req.result <- &Result{ID: req.id, Err: ctx.Err()}:
			default:
			}
			continue
		}
		run(req)
	}
}
