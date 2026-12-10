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
