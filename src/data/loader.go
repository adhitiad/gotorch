package data

import (
	"context"
	"errors"
	"fmt"
	"io"
	"sync"
	"sync/atomic"

	"github.com/adhitiad/gotorch/src/errs"
)

const (
	// MaxWorkers membatasi jumlah worker prefetch per iterator.
	MaxWorkers = 64
	// MaxPrefetch membatasi kedalaman antrean batch.
	MaxPrefetch = 1024
)

// OrderingMode menentukan urutan batch yang dihasilkan iterator.
type OrderingMode string

const (
	// OrderingDeterministic menghasilkan batch dalam urutan indeks batch
	// (mode default NewDataLoader).
	OrderingDeterministic OrderingMode = "deterministic"
	// OrderingUnordered menghasilkan batch dalam urutan penyelesaian
	// worker; konsumen tidak boleh bergantung pada urutan.
	OrderingUnordered OrderingMode = "unordered"
)

// LoaderOptions mengonfigurasi perilaku opsional DataLoader.
type LoaderOptions struct {
	// Ordering memilih mode urutan; kosong berarti OrderingDeterministic.
	Ordering OrderingMode
	// MaxBatchBytes membatasi estimasi total byte satu batch; nol berarti
	// nonaktif. Bila positif, EstimateSampleBytes wajib diisi.
	MaxBatchBytes int64
	// EstimateSampleBytes mengestimasi ukuran satu sampel untuk anggaran
	// memori. Estimator dimiliki pemanggil dan harus mencerminkan skema
	// field sampelnya; nilai sampel di loader hanya dipinjam, bukan dimiliki.
	EstimateSampleBytes func(Sample) (int64, error)
}

// Validate memeriksa opsi loader.
func (o LoaderOptions) Validate() error {
	switch o.Ordering {
	case "", OrderingDeterministic, OrderingUnordered:
	default:
		return fmt.Errorf("%w: unknown ordering mode %q", errs.ErrInvalidArgument, o.Ordering)
	}
	if o.MaxBatchBytes < 0 {
		return fmt.Errorf("%w: negative max batch bytes %d", errs.ErrInvalidArgument, o.MaxBatchBytes)
	}
	if o.MaxBatchBytes > 0 && o.EstimateSampleBytes == nil {
		return fmt.Errorf("%w: max batch bytes requires an estimate function", errs.ErrInvalidArgument)
	}
	return nil
}

type batchResult struct {
	index int64
	batch *Batch
	err   error
}

// DataLoader merangkai Dataset, Sampler, dan Batcher menjadi aliran batch dengan
// worker dan antrean terbatas. DataLoader tidak memiliki goroutine atau channel
// sebelum Iterate dipanggil, tidak menyimpan cursor, dan tidak menutup dataset
// masukan. Satu nilai dapat dipakai ulang untuk beberapa epoch.
//
// Mode urutan default deterministik (indeks batch); OrderingUnordered
// tersedia lewat NewDataLoaderWithOptions. Tidak ada transfer pinned-memory:
// prefetch hanya goroutine dan channel di atas memori host yang sama karena
// tidak ada backend pinned di core.
type DataLoader struct {
	batcher             *Batcher
	dataset             Dataset
	sampler             Sampler
	workers             int
	prefetch            int
	ordering            OrderingMode
	maxBatchBytes       int64
	estimateSampleBytes func(Sample) (int64, error)
}

// NewDataLoader membentuk loader dengan mode urutan deterministik dan tanpa
// anggaran memori batch. Lihat NewDataLoaderWithOptions untuk opsi lanjutan.
func NewDataLoader(batcher *Batcher, dataset Dataset, sampler Sampler, workers, prefetch int) (*DataLoader, error) {
	return NewDataLoaderWithOptions(batcher, dataset, sampler, workers, prefetch, LoaderOptions{})
}

// NewDataLoaderWithOptions membentuk loader dengan opsi tambahan (mode
// urutan dan anggaran memori batch). Jumlah worker harus dalam
// [1, MaxWorkers] dan kedalaman prefetch dalam [0, MaxPrefetch]. Batas ini
// menjaga goroutine, channel, dan memori tetap terukur.
func NewDataLoaderWithOptions(batcher *Batcher, dataset Dataset, sampler Sampler, workers, prefetch int, opts LoaderOptions) (*DataLoader, error) {
	if err := opts.Validate(); err != nil {
		return nil, err
	}
	if isNil(batcher) || isNil(dataset) || isNil(sampler) {
		return nil, fmt.Errorf("%w: nil batcher, dataset or sampler", errs.ErrInvalidArgument)
	}
	if workers < 1 || workers > MaxWorkers {
		return nil, fmt.Errorf("%w: worker count %d outside [1,%d]", errs.ErrInvalidArgument, workers, MaxWorkers)
	}
	if prefetch < 0 || prefetch > MaxPrefetch {
		return nil, fmt.Errorf("%w: prefetch %d outside [0,%d]", errs.ErrInvalidArgument, prefetch, MaxPrefetch)
	}
	ordering := opts.Ordering
	if ordering == "" {
		ordering = OrderingDeterministic
	}
	return &DataLoader{
		batcher:             batcher,
		dataset:             dataset,
		sampler:             sampler,
		workers:             workers,
		prefetch:            prefetch,
		ordering:            ordering,
		maxBatchBytes:       opts.MaxBatchBytes,
		estimateSampleBytes: opts.EstimateSampleBytes,
	}, nil
}

// Len mengembalikan jumlah batch yang dihasilkan sampler. Loader nil memiliki panjang nol.
func (l *DataLoader) Len() int64 {
	if l == nil {
		return 0
	}
	return l.batcher.BatchCount(l.sampler.Len())
}

// Workers mengembalikan jumlah worker yang dikonfigurasi. Loader nil mengembalikan nol.
func (l *DataLoader) Workers() int {
	if l == nil {
		return 0
	}
	return l.workers
}

// Prefetch mengembalikan kedalaman antrean yang dikonfigurasi. Loader nil mengembalikan nol.
func (l *DataLoader) Prefetch() int {
	if l == nil {
		return 0
	}
	return l.prefetch
}

// Ordering mengembalikan mode urutan loader. Loader nil mengembalikan "".
func (l *DataLoader) Ordering() OrderingMode {
	if l == nil {
		return ""
	}
	return l.ordering
}

// Iterate memulai pipeline dan mengembalikan iterator yang harus ditutup oleh
// pemanggil. Batch dihasilkan dalam urutan indeks batch meski worker selesai di
// luar urutan. Pipeline berhenti pada pembatalan, error worker, atau akhir epoch.
func (l *DataLoader) Iterate(ctx context.Context) (*BatchIterator, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if l == nil {
		return nil, fmt.Errorf("%w: nil data loader", errs.ErrInvalidState)
	}
	runCtx, cancel := context.WithCancel(ctx)
	limit := l.workers + l.prefetch
	iterator := &BatchIterator{
		ctx:                 runCtx,
		cancel:              cancel,
		jobs:                make(chan int64, l.prefetch),
		results:             make(chan batchResult, l.workers),
		ordered:             make(chan batchResult, limit),
		count:               l.Len(),
		limit:               limit,
		pending:             make(map[int64]batchResult, limit),
		ordering:            l.ordering,
		maxBatchBytes:       l.maxBatchBytes,
		estimateSampleBytes: l.estimateSampleBytes,
	}
	iterator.wg.Add(1)
	go iterator.dispatch(l.batcher, l.dataset, l.sampler)
	for worker := 0; worker < l.workers; worker++ {
		iterator.wg.Add(1)
		go iterator.work(l.batcher, l.dataset, l.sampler)
	}
	return iterator, nil
}

// BatchIterator membaca batch hasil pipeline. Satu iterator hanya boleh
// dipakai oleh satu konsumen untuk Next; Close boleh dipanggil dari
// goroutine lain untuk membuka blokir Next yang sedang menunggu, dan Next
// setelah Close mengembalikan ErrInvalidState kecuali kegagalan pipeline
// yang sudah tersimpan didahulukan.
type BatchIterator struct {
	ctx                 context.Context
	cancel              context.CancelFunc
	jobs                chan int64
	results             chan batchResult
	ordered             chan batchResult
	count               int64
	limit               int
	submitted           int64
	pending             map[int64]batchResult
	mu                  sync.Mutex
	err                 error
	once                sync.Once
	wg                  sync.WaitGroup
	ordering            OrderingMode
	maxBatchBytes       int64
	estimateSampleBytes func(Sample) (int64, error)
	explicitClose       atomic.Bool
}

func (it *BatchIterator) work(batcher *Batcher, dataset Dataset, sampler Sampler) {
	defer it.wg.Done()
	for {
		select {
		case <-it.ctx.Done():
			return
		case index, ok := <-it.jobs:
			if !ok {
				return
			}
			// Jangan memulai bacaan baru setelah pipeline dibatalkan.
			// Tanpa pemeriksaan ini, select di atas dapat memilih cabang
			// job yang sudah siap bersamaan dengan ctx.Done dan membuka
			// bacaan dataset setelah failure/Close teramati konsumen.
			if it.ctx.Err() != nil {
				return
			}
			batch, err := it.buildBatch(batcher, dataset, sampler, index)
			select {
			case it.results <- batchResult{index: index, batch: batch, err: err}:
			case <-it.ctx.Done():
				return
			}
		}
	}
}

// buildBatch menjalankan satu job worker dengan isolasi panic dan
// penegakan anggaran memori batch. Panic dari dataset, sampler, atau
// collate dikonversi menjadi error pipeline (membungkus
// errs.ErrInvalidState, nilai panic dipertahankan untuk diagnosis)
// alih-alih menjatuhkan proses; worker sendiri stateless per job sehingga
// pemulihan aman dan kegagalan diteruskan lewat jalur error yang sama.
func (it *BatchIterator) buildBatch(batcher *Batcher, dataset Dataset, sampler Sampler, index int64) (batch *Batch, err error) {
	defer func() {
		if recovered := recover(); recovered != nil {
			batch = nil
			err = fmt.Errorf("%w: data loader worker panic: %v", errs.ErrInvalidState, recovered)
		}
	}()
	batch, err = batcher.Batch(it.ctx, dataset, sampler, index)
	if err != nil {
		return nil, err
	}
	if it.maxBatchBytes > 0 {
		if budgetErr := it.checkBatchBudget(batch); budgetErr != nil {
			return nil, budgetErr
		}
	}
	return batch, nil
}

// checkBatchBudget menjumlahkan estimasi ukuran sampel dalam batch dan
// menolak batch yang melebihi anggaran. Penjumlahan berhenti begitu
// anggaran terlampaui sehingga tidak ada overflow pada akumulasi.
func (it *BatchIterator) checkBatchBudget(batch *Batch) error {
	var total int64
	for _, sample := range batch.Samples() {
		size, err := it.estimateSampleBytes(sample)
		if err != nil {
			return fmt.Errorf("data loader: estimate sample bytes: %w", err)
		}
		if size < 0 {
			return fmt.Errorf("%w: negative sample size estimate %d", errs.ErrInvalidArgument, size)
		}
		total += size
		if total > it.maxBatchBytes {
			return fmt.Errorf("%w: batch exceeds memory budget: estimate %d bytes > limit %d bytes", errs.ErrInvalidArgument, total, it.maxBatchBytes)
		}
	}
	return nil
}

func (it *BatchIterator) dispatch(batcher *Batcher, dataset Dataset, sampler Sampler) {
	defer it.wg.Done()
	defer close(it.ordered)
	emitted := int64(0)
	inFlight := 0
	for emitted < it.count || inFlight > 0 {
		for it.submitted < it.count && inFlight < it.limit {
			select {
			case it.jobs <- it.submitted:
				it.submitted++
				inFlight++
			case <-it.ctx.Done():
				return
			}
		}
		if result, ok := it.pending[emitted]; ok {
			delete(it.pending, emitted)
			emitted++
			select {
			case it.ordered <- result:
			case <-it.ctx.Done():
				return
			}
			continue
		}
		select {
		case result := <-it.results:
			inFlight--
			if result.err != nil {
				// Error context dari worker saat pipeline sendiri sedang
				// dibatalkan (Close eksplisit atau pembatalan pemanggil)
				// bukan kegagalan baru: Next menampilkan error context
				// lewat jalurnya sendiri. Tanpa ini, Next setelah Close
				// bersih bisa mengembalikan Canceled dari error tersimpan
				// alih-alih ErrInvalidState.
				if (errors.Is(result.err, context.Canceled) || errors.Is(result.err, context.DeadlineExceeded)) && it.ctx.Err() != nil {
					return
				}
				it.fail(result.err)
				return
			}
			if it.ordering == OrderingUnordered {
				emitted++
				select {
				case it.ordered <- result:
				case <-it.ctx.Done():
					return
				}
				continue
			}
			it.pending[result.index] = result
		case <-it.ctx.Done():
			return
		}
	}
}

// Next mengembalikan batch berikutnya dalam urutan, io.EOF pada akhir epoch,
// ctx.Err() pada pembatalan, atau error worker pertama yang gagal.
func (it *BatchIterator) Next(ctx context.Context) (*Batch, error) {
	if err := checkContext(ctx); err != nil {
		return nil, err
	}
	if it == nil {
		return nil, fmt.Errorf("%w: nil batch iterator", errs.ErrInvalidState)
	}
	if err := it.loadError(); err != nil {
		return nil, err
	}
	if it.explicitClose.Load() {
		return nil, fmt.Errorf("%w: batch iterator closed", errs.ErrInvalidState)
	}
	select {
	case result, ok := <-it.ordered:
		if !ok {
			// Tangkap error context sebelum cleanup membatalkan context
			// iterator sendiri. Dispatcher menutup ordered juga saat
			// pipeline dibatalkan; EOF hanya untuk penyelesaian normal.
			ctxErr := it.ctx.Err()
			it.cleanup()
			if err := it.loadError(); err != nil {
				return nil, err
			}
			if ctxErr != nil {
				it.fail(ctxErr)
				return nil, ctxErr
			}
			return nil, io.EOF
		}
		return result.batch, nil
	case <-ctx.Done():
		// Jangan menunggu worker di sini: Next harus kembali segera saat
		// pembatalan; Close adalah titik sinkronisasi yang menunggu worker
		// keluar (read yang sedang berjalan tidak dapat diinterrupt).
		it.fail(ctx.Err())
		return nil, ctx.Err()
	case <-it.ctx.Done():
		if err := it.loadError(); err != nil {
			return nil, err
		}
		if err := ctx.Err(); err != nil {
			it.fail(err)
			return nil, err
		}
		err := it.ctx.Err()
		it.fail(err)
		return nil, err
	}
}

// Close menghentikan pipeline dan menunggu semua worker keluar. Pemanggilan
// berulang tidak melakukan apa-apa dan tidak mengembalikan error.
func (it *BatchIterator) Close() error {
	if it == nil {
		return fmt.Errorf("%w: nil batch iterator", errs.ErrInvalidState)
	}
	it.explicitClose.Store(true)
	it.cleanup()
	return nil
}

func (it *BatchIterator) fail(err error) {
	it.mu.Lock()
	if it.err == nil {
		it.err = fmt.Errorf("data loader stopped: %w", err)
	}
	it.mu.Unlock()
	it.cancel()
}

func (it *BatchIterator) loadError() error {
	it.mu.Lock()
	defer it.mu.Unlock()
	return it.err
}

func (it *BatchIterator) cleanup() {
	it.once.Do(func() {
		it.cancel()
		it.wg.Wait()
	})
}
