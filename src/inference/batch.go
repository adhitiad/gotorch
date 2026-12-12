package inference

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// BatchConfig mengatur konfigurasi pemrosesan batch.
type BatchConfig struct {
	// MaxBatchSize adalah jumlah maksimal permintaan dalam satu batch.
	MaxBatchSize int
	// MaxWaitTime adalah waktu tunggu maksimal sebelum batch diproses meski belum penuh.
	MaxWaitTime time.Duration
	// MaxPending adalah jumlah maksimal permintaan yang menunggu dalam antrean batch.
	MaxPending int
}

// DefaultBatchConfig mengembalikan konfigurasi batch default.
func DefaultBatchConfig() BatchConfig {
	return BatchConfig{
		MaxBatchSize: 32,
		MaxWaitTime:  10 * time.Millisecond,
		MaxPending:   1024,
	}
}

// Validate memeriksa konfigurasi batch.
func (c BatchConfig) Validate() error {
	if c.MaxBatchSize < 1 {
		return fmt.Errorf("%w: maxBatchSize harus positif, dapat %d", errs.ErrInvalidArgument, c.MaxBatchSize)
	}
	if c.MaxWaitTime < 0 {
		return fmt.Errorf("%w: maxWaitTime harus non-negatif, dapat %v", errs.ErrInvalidArgument, c.MaxWaitTime)
	}
	if c.MaxPending < 1 {
		return fmt.Errorf("%w: maxPending harus positif, dapat %d", errs.ErrInvalidArgument, c.MaxPending)
	}
	return nil
}

// BatchRequest adalah satu permintaan dalam batch.
type BatchRequest struct {
	// ID adalah identifikasi unik permintaan.
	ID int64
	// Input adalah data input untuk inferensi.
	Input any
	// Result adalah saluran untuk mengembalikan hasil.
	Result chan *Result
}

// BatchResult adalah hasil dari pemrosesan batch.
type BatchResult struct {
	// IDs adalah ID permintaan dalam batch.
	IDs []int64
	// Data adalah hasil untuk setiap ID yang sesuai.
	Data []any
	// Errs adalah kesalahan untuk setiap ID yang sesuai.
	Errs []error
}

// BatchInferFunc memproses sejumlah permintaan dalam satu batch.
type BatchInferFunc func(ctx context.Context, requests []BatchRequest) (BatchResult, error)

// BatchSession mengelola inferensi dalam batch dengan pembatalan yang aman.
type BatchSession struct {
	mu       sync.Mutex
	status   SessionStatus
	config   BatchConfig
	infer    BatchInferFunc
	reqCh    chan BatchRequest
	wg       sync.WaitGroup
	ctx      context.Context
	cancel   context.CancelFunc
	stopping chan struct{}
	done     chan struct{}
	nextID   int64
}

// NewBatchSession membuat BatchSession baru.
func NewBatchSession(config BatchConfig, infer BatchInferFunc) (*BatchSession, error) {
	if err := config.Validate(); err != nil {
		return nil, err
	}
	if infer == nil {
		return nil, fmt.Errorf("%w: fungsi infer diperlukan", errs.ErrInvalidArgument)
	}
	return &BatchSession{
		status:   SessionStatusNew,
		config:   config,
		infer:    infer,
		reqCh:    make(chan BatchRequest, config.MaxPending),
		stopping: make(chan struct{}),
		done:     make(chan struct{}),
	}, nil
}

// Start memulai pekerja batch.
func (s *BatchSession) Start(ctx context.Context) error {
	if ctx == nil {
		return errs.ErrInvalidArgument
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.status != SessionStatusNew {
		return fmt.Errorf("%w: sesi sudah dimulai atau ditutup, status saat ini %s", errs.ErrInvalidState, s.status)
	}
	s.status = SessionStatusRunning
	s.ctx, s.cancel = context.WithCancel(ctx)

	s.wg.Add(1)
	go s.batchWorker()
	return nil
}

// batchWorker mengumpulkan permintaan menjadi batch dan memprosesnya.
func (s *BatchSession) batchWorker() {
	defer s.wg.Done()

	batch := make([]BatchRequest, 0, s.config.MaxBatchSize)
	timer := time.NewTimer(s.config.MaxWaitTime)
	defer timer.Stop()

	for {
		select {
		case <-s.stopping:
			// Proses batch berjalan, lalu kuras antrean yang sudah
			// diterima sebelum keluar (seperti Session.worker):
			// berhenti memilih stopping secara acak terhadap reqCh
			// yang siap akan menghilangkan pekerjaan terantre secara
			// senyap dan pemanggilnya menggantung selamanya.
			if len(batch) > 0 {
				s.processBatch(batch)
				batch = batch[:0]
			}
			for {
				select {
				case req, ok := <-s.reqCh:
					if !ok {
						return
					}
					batch = append(batch, req)
					if len(batch) >= s.config.MaxBatchSize {
						s.processBatch(batch)
						batch = batch[:0]
					}
				default:
					if len(batch) > 0 {
						s.processBatch(batch)
					}
					return
				}
			}
		case req, ok := <-s.reqCh:
			if !ok {
				if len(batch) > 0 {
					s.processBatch(batch)
				}
				return
			}
			batch = append(batch, req)
			if len(batch) >= s.config.MaxBatchSize {
				s.processBatch(batch)
				batch = batch[:0]
				timer.Reset(s.config.MaxWaitTime)
			}
		case <-timer.C:
			if len(batch) > 0 {
				s.processBatch(batch)
				batch = batch[:0]
			}
			timer.Reset(s.config.MaxWaitTime)
		}
	}
}

// processBatch memproses satu batch permintaan.
func (s *BatchSession) processBatch(batch []BatchRequest) {
	if len(batch) == 0 {
		return
	}

	ctx := s.ctx
	if ctx == nil {
		ctx = context.Background()
	}

	result, err := s.infer(ctx, batch)
	if err != nil {
		// Jika batch gagal, semua permintaan gagal.
		for _, req := range batch {
			deliverBatchResult(req, &Result{ID: req.ID, Err: err})
		}
		return
	}

	// Pastikan panjang hasil sesuai
	if len(result.IDs) != len(batch) || len(result.Data) != len(batch) || len(result.Errs) != len(batch) {
		err = fmt.Errorf("%w: batch result length mismatch: IDs=%d data=%d errs=%d batch=%d",
			errs.ErrInvalidState, len(result.IDs), len(result.Data), len(result.Errs), len(batch))
		for _, req := range batch {
			deliverBatchResult(req, &Result{ID: req.ID, Err: err})
		}
		return
	}

	for i, req := range batch {
		deliverBatchResult(req, &Result{ID: result.IDs[i], Data: result.Data[i], Err: result.Errs[i]})
	}
}

// deliverBatchResult menyampaikan tepat satu hasil ke channel hasil
// request. Channel hasil berkapasitas 1 dan dibuat per-request di
// Submit, dan processBatch adalah satu-satunya pengirim untuk request
// tersebut, sehingga pengiriman ini tidak pernah memblokir dan tidak
// boleh bersaing dengan ctx.Done(): ketika ctx sesi sudah batal,
// select antara kirim-yang-siap dan Done memilih acak dan dapat
// membuang hasil, membuat pemanggil menggantung selamanya.
func deliverBatchResult(req BatchRequest, result *Result) {
	req.Result <- result
}

// Stop menghentikan penerimaan permintaan baru tetapi menyelesaikan batch yang sedang diproses.
func (s *BatchSession) Stop() error {
	s.mu.Lock()
	if s.status != SessionStatusRunning {
		s.mu.Unlock()
		return fmt.Errorf("%w: sesi tidak sedang berjalan, status saat ini %s", errs.ErrInvalidState, s.status)
	}
	s.status = SessionStatusStopped
	close(s.stopping)
	s.mu.Unlock()

	s.wg.Wait()
	return nil
}

// Close menutup sesi, membatalkan permintaan yang sedang diproses, dan menunggu semua pekerja berhenti.
func (s *BatchSession) Close() error {
	s.mu.Lock()
	if s.status == SessionStatusClosed {
		s.mu.Unlock()
		<-s.done
		return nil
	}
	s.status = SessionStatusClosed
	s.mu.Unlock()

	if s.cancel != nil {
		s.cancel()
	}

	select {
	case <-s.stopping:
	default:
		close(s.stopping)
	}

	s.wg.Wait()
	close(s.done)
	return nil
}

// Submit mengajukan satu permintaan ke batch.
func (s *BatchSession) Submit(ctx context.Context, input any) (<-chan *Result, error) {
	if ctx == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	// Pemeriksaan status dan enqueue dalam satu pegangan s.mu (meniru
	// Session.Submit): Stop mengubah status juga di bawah mu, sehingga
	// enqueue yang berhasil selalu mendahului penutupan stopping dan
	// pasti ditemukan drain batchWorker.
	s.mu.Lock()
	if s.status != SessionStatusRunning {
		s.mu.Unlock()
		return nil, fmt.Errorf("%w: sesi tidak sedang berjalan, status saat ini %s", errs.ErrInvalidState, s.status)
	}
	s.nextID++
	id := s.nextID

	resultCh := make(chan *Result, 1)
	req := BatchRequest{ID: id, Input: input, Result: resultCh}

	select {
	case s.reqCh <- req:
		s.mu.Unlock()
		return resultCh, nil
	case <-ctx.Done():
		s.mu.Unlock()
		return nil, ctx.Err()
	case <-s.stopping:
		s.mu.Unlock()
		return nil, fmt.Errorf("%w: sesi sedang berhenti", errs.ErrInvalidState)
	}
}

// Status mengembalikan status siklus hidup sesi saat ini.
func (s *BatchSession) Status() SessionStatus {
	if s == nil {
		return SessionStatusNew
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.status
}

// IsRunning mengembalikan true jika sesi dalam status Running.
func (s *BatchSession) IsRunning() bool {
	return s.Status() == SessionStatusRunning
}
