package gateway

import (
	"context"
	"fmt"
	"sort"
	"sync"
	"sync/atomic"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// BatcherConfig mengontrol koalesensi EmbedBatcher. Jendela waktu kecil
// menunda item pertama agar item konkuren berikutnya bergabung; ukuran
// batch memicu flush segera tanpa menunggu jendela.
type BatcherConfig struct {
	MaxBatchSize int
	Window       time.Duration
	// MaxPending membatasi item yang menunggu dalam satu batcher.
	// Nol berarti default 4096. Item yang melebihi batas ditolak
	// ErrResourceExhausted segera, bukan menumpuk tanpa batas saat
	// backend macet.
	MaxPending int
}

func (c BatcherConfig) withDefaults() BatcherConfig {
	if c.MaxBatchSize == 0 {
		c.MaxBatchSize = 32
	}
	if c.Window == 0 {
		c.Window = 10 * time.Millisecond
	}
	if c.MaxPending == 0 {
		c.MaxPending = 4096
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
	if c.MaxPending < 1 {
		return fmt.Errorf("%w: embed batcher max pending must be positive", errs.ErrInvalidArgument)
	}
	return nil
}

type batchItem struct {
	input string
	ctx   context.Context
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
	runMu   sync.Mutex // menserialkan panggilan backend antar-batch
	pending []*batchItem
	timer   *time.Timer

	batches int64
	items   int64
	maxSeen int64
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
	item := &batchItem{input: input, ctx: ctx, done: make(chan batchResult, 1)}

	b.mu.Lock()
	if len(b.pending) >= b.cfg.MaxPending {
		b.mu.Unlock()
		return nil, fmt.Errorf("%w: embed batch pending full (%d)", errs.ErrResourceExhausted, b.cfg.MaxPending)
	}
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

// BatcherStats adalah agregat ukuran batch yang pernah dijalankan
// batcher ini: jumlah batch, total item di dalamnya, ukuran batch
// terbesar, dan item yang sedang menunggu.
type BatcherStats struct {
	Batches  int64 `json:"batches"`
	Items    int64 `json:"items"`
	MaxBatch int64 `json:"max_batch"`
	Pending  int64 `json:"pending"`
}

// Stats mengembalikan statistik batch saat ini.
func (b *EmbedBatcher) Stats() BatcherStats {
	if b == nil {
		return BatcherStats{}
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	return BatcherStats{
		Batches:  b.batches,
		Items:    b.items,
		MaxBatch: b.maxSeen,
		Pending:  int64(len(b.pending)),
	}
}

// BatcherStatView memasangkan statistik satu batcher dengan kunci
// kandidat routernya (workerID@digest descriptor).
type BatcherStatView struct {
	CandidateKey string       `json:"candidate_key"`
	Stats        BatcherStats `json:"stats"`
}

// BatcherStats mengembalikan statistik semua embed batcher router
// terurut kunci kandidat.
func (r *Router) BatcherStats() []BatcherStatView {
	r.batchMu.Lock()
	defer r.batchMu.Unlock()
	views := make([]BatcherStatView, 0, len(r.batchers))
	for key, batcher := range r.batchers {
		views = append(views, BatcherStatView{CandidateKey: key, Stats: batcher.Stats()})
	}
	sort.Slice(views, func(i, j int) bool { return views[i].CandidateKey < views[j].CandidateKey })
	return views
}

func (b *EmbedBatcher) takeLocked() []*batchItem {
	items := b.pending
	b.pending = nil
	if len(items) > 0 {
		b.batches++
		b.items += int64(len(items))
		if int64(len(items)) > b.maxSeen {
			b.maxSeen = int64(len(items))
		}
	}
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
	// Satu panggilan backend dalam satu waktu per batcher: batch
	// penuh yang men-spawn goroutine tidak menumpuk panggilan
	// konkuren tak terbatas ke backend yang sama.
	b.runMu.Lock()
	defer b.runMu.Unlock()
	inputs := make([]string, len(items))
	for i, item := range items {
		inputs[i] = item.input
	}
	// Konteks batch: nilai dari konteks pemanggil pertama tanpa
	// pembatalannya; batch hanya dibatalkan bila SEMUA pemanggil dalam
	// batch sudah pergi (AfterFunc per item ctx). Satu pemanggil yang
	// pergi tidak membatalkan hasil item lain, tetapi backend yang
	// menggantung selamanya tidak lagi mengunci runMu tanpa batas.
	batchCtx, cancelBatch := context.WithCancel(context.WithoutCancel(items[0].ctx))
	defer cancelBatch()
	var remaining int32 = int32(len(items))
	stops := make([]func() bool, 0, len(items))
	for _, item := range items {
		stops = append(stops, context.AfterFunc(item.ctx, func() {
			if atomic.AddInt32(&remaining, -1) == 0 {
				cancelBatch()
			}
		}))
	}
	defer func() {
		for _, stop := range stops {
			stop()
		}
	}()
	// Backend berjalan di goroutine batch internal; panic backend
	// dipulihkan menjadi error per item alih-alih membunuh proses
	// (regresi D2-6).
	vectors, err := func() (vecs [][]float64, err error) {
		defer func() {
			if p := recover(); p != nil {
				vecs = nil
				err = fmt.Errorf("%w: embed backend panic: %v", errs.ErrInvalidState, p)
			}
		}()
		return b.backend.Embed(batchCtx, inputs)
	}()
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
