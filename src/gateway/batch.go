package gateway

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// BatcherConfig mengontrol koalesensi EmbedBatcher. Jendela waktu kecil
// menunda item pertama agar item konkuren berikutnya bergabung; ukuran
// batch memicu flush segera tanpa menunggu jendela.
type BatcherConfig struct {
	MaxBatchSize int
	Window       time.Duration
}

func (c BatcherConfig) withDefaults() BatcherConfig {
	if c.MaxBatchSize == 0 {
		c.MaxBatchSize = 32
	}
	if c.Window == 0 {
		c.Window = 10 * time.Millisecond
	}
	return c
}

func (c BatcherConfig) Validate() error {
	c = c.withDefaults()
	if c.MaxBatchSize < 1 {
		return fmt.Errorf("%w: embed batcher max batch size must be positive", errs.ErrInvalidArgument)
	}
	if c.Window < 0 {
		return fmt.Errorf("%w: embed batcher window must be non-negative", errs.ErrInvalidArgument)
	}
	return nil
}

type batchItem struct {
	input string
	done  chan batchResult
}

type batchResult struct {
	vector []float64
	err    error
}

// EmbedBatcher mengkoalesensi request embedding satu-input konkuren ke
// panggilan backend tunggal per batch (urutan input = urutan hasil).
// Batching generation tidak dilakukan: kontrak backend chat tidak
// mengekspos batching decoding, dan memalsukannya dengan eksekusi
// sekuensial akan menyesatkan. Aman untuk pemakaian bersamaan.
type EmbedBatcher struct {
	backend EmbedBackend
	cfg     BatcherConfig

	mu      sync.Mutex
	pending []*batchItem
	timer   *time.Timer
}

// NewEmbedBatcher membuat batcher untuk satu backend.
func NewEmbedBatcher(backend EmbedBackend, cfg BatcherConfig) (*EmbedBatcher, error) {
	if backend == nil {
		return nil, fmt.Errorf("%w: embed batcher backend is nil", errs.ErrInvalidArgument)
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return &EmbedBatcher{backend: backend, cfg: cfg.withDefaults()}, nil
}

// EmbedOne mengantrikan satu input dan menunggu vektor hasil batch-nya.
// Bila ctx batal saat masih antre, item dikeluarkan dari batch dan tidak
// pernah mencapai backend.
func (b *EmbedBatcher) EmbedOne(ctx context.Context, input string) ([]float64, error) {
	if ctx == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	item := &batchItem{input: input, done: make(chan batchResult, 1)}

	b.mu.Lock()
	b.pending = append(b.pending, item)
	if len(b.pending) == 1 && b.cfg.Window > 0 {
		b.timer = time.AfterFunc(b.cfg.Window, b.flush)
	}
	if len(b.pending) >= b.cfg.MaxBatchSize {
		items := b.takeLocked()
		b.mu.Unlock()
		go b.runBatch(items)
	} else {
		b.mu.Unlock()
	}

	select {
	case res := <-item.done:
		return res.vector, res.err
	case <-ctx.Done():
		b.mu.Lock()
		for i, pending := range b.pending {
			if pending == item {
				b.pending = append(b.pending[:i], b.pending[i+1:]...)
				break
			}
		}
		b.mu.Unlock()
		return nil, ctx.Err()
	}
}

// Embed meng-embed banyak input: satu input dirutekan ke EmbedOne,
// banyak input dipanggil langsung ke backend dalam chunk MaxBatchSize
// (pemanggil sudah membatch sendiri).
func (b *EmbedBatcher) Embed(ctx context.Context, inputs []string) ([][]float64, error) {
	if ctx == nil {
		return nil, errs.ErrInvalidArgument
	}
	if len(inputs) == 0 {
		return nil, fmt.Errorf("%w: embed inputs are required", errs.ErrInvalidArgument)
	}
	if len(inputs) == 1 {
		vec, err := b.EmbedOne(ctx, inputs[0])
		if err != nil {
			return nil, err
		}
		return [][]float64{vec}, nil
	}
	out := make([][]float64, 0, len(inputs))
	for start := 0; start < len(inputs); start += b.cfg.MaxBatchSize {
		end := start + b.cfg.MaxBatchSize
		if end > len(inputs) {
			end = len(inputs)
		}
		vectors, err := b.backend.Embed(ctx, inputs[start:end])
		if err != nil {
			return out, err
		}
		out = append(out, vectors...)
	}
	return out, nil
}

func (b *EmbedBatcher) takeLocked() []*batchItem {
	items := b.pending
	b.pending = nil
	if b.timer != nil {
		b.timer.Stop()
		b.timer = nil
	}
	return items
}

func (b *EmbedBatcher) flush() {
	b.mu.Lock()
	items := b.takeLocked()
	b.mu.Unlock()
	if len(items) > 0 {
		b.runBatch(items)
	}
}

func (b *EmbedBatcher) runBatch(items []*batchItem) {
	inputs := make([]string, len(items))
	for i, item := range items {
		inputs[i] = item.input
	}
	// Context background: satu pemanggil yang pergi tidak boleh membatalkan
	// hasil item lain dalam batch yang sama.
	vectors, err := b.backend.Embed(context.Background(), inputs)
	if err != nil {
		for _, item := range items {
			item.done <- batchResult{err: err}
		}
		return
	}
	if len(vectors) != len(items) {
		wrapped := fmt.Errorf("%w: embed backend returned %d vectors for %d inputs", errs.ErrInternal, len(vectors), len(items))
		for _, item := range items {
			item.done <- batchResult{err: wrapped}
		}
		return
	}
	for i, item := range items {
		item.done <- batchResult{vector: vectors[i]}
	}
}
