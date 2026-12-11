// Package inference menyediakan sesi inferensi dengan siklus hidup dan kebijakan
// permintaan bersamaan yang aman. Setiap sesi memproses permintaan melalui jumlah
// pekerja tetap dengan antrean terbatas, menghormasi pembatalan konteks, dan aman
// untuk pemanggilan bersamaan.
package inference

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"

	"github.com/adhitiad/gotorch/src/errs"
)

// SessionStatus mewakili status siklus hidup sesi inferensi.
type SessionStatus int

const (
	// SessionStatusNew adalah status awal setelah konstruksi.
	SessionStatusNew SessionStatus = iota
	// SessionStatusRunning berarti pekerja aktif dan menerima permintaan.
	SessionStatusRunning
	// SessionStatusStopped berarti tidak menerima permintaan baru; permintaan
	// yang sedang berjalan akan diselesaikan.
	SessionStatusStopped
	// SessionStatusClosed berarti sesi ditutup sepenuhnya.
	SessionStatusClosed
)

// String mengembalikan nama status yang dapat dibaca manusia.
func (s SessionStatus) String() string {
	switch s {
	case SessionStatusNew:
		return "new"
	case SessionStatusRunning:
		return "running"
	case SessionStatusStopped:
		return "stopped"
	case SessionStatusClosed:
		return "closed"
	default:
		return fmt.Sprintf("unknown(%d)", int(s))
	}
}

// InferFunc memproses satu permintaan inferensi. Menerima konteks dan input,
// lalu mengembalikan hasil atau kesalahan.
type InferFunc func(ctx context.Context, input any) (any, error)

// Result adalah hasil dari satu permintaan inferensi.
type Result struct {
	// ID adalah identifikasi unik permintaan.
	ID int64
	// Data adalah hasil inferensi, atau nil jika ada kesalahan.
	Data any
	// Err adalah kesalahan selama inferensi, atau nil jika berhasil.
	Err error
}

// SessionStats menyimpan statistik sesi.
type SessionStats struct {
	RequestsSubmitted int64
	RequestsCompleted int64
	RequestsFailed    int64
	RequestsRejected  int64
	ActiveRequests    int64
}

// Session memproses permintaan inferensi melalui jumlah pekerja tetap dengan
// antrean terbatas. Aman untuk pemanggilan bersamaan.
type Session struct {
	mu         sync.RWMutex
	status     SessionStatus
	maxWorkers int
	maxQueue   int
	infer      InferFunc
	reqCh      chan func() // setiap fungsi melakukan satu inferensi dan mengirim hasil
	wg         sync.WaitGroup
	ctx        context.Context
	cancel     context.CancelFunc
	stopping   chan struct{} // ditutup saat Stop dipanggil
	done       chan struct{} // ditutup saat sesi sepenuhnya ditutup
	nextID     atomic.Int64
	stats      SessionStats
}

// NewSession membuat sesi inferensi baru dalam status New.
// maxWorkers harus positif; maxQueue harus non-negatif; infer harus non-nil.
func NewSession(maxWorkers, maxQueue int, infer InferFunc) (*Session, error) {
	if maxWorkers < 1 {
		return nil, fmt.Errorf("%w: maxWorkers harus positif, dapat %d", errs.ErrInvalidArgument, maxWorkers)
	}
	if maxQueue < 0 {
		return nil, fmt.Errorf("%w: maxQueue harus non-negatif, dapat %d", errs.ErrInvalidArgument, maxQueue)
	}
	if infer == nil {
		return nil, fmt.Errorf("%w: fungsi infer diperlukan", errs.ErrInvalidArgument)
	}
	return &Session{
		status:     SessionStatusNew,
		maxWorkers: maxWorkers,
		maxQueue:   maxQueue,
		infer:      infer,
		reqCh:      make(chan func(), maxQueue),
		stopping:   make(chan struct{}),
		done:       make(chan struct{}),
	}, nil
}

// Start memulai pekerja sesi dan mengubah status ke Running. Harus dipanggil
// sebelum Submit. Tidak aman memulai sesi yang sudah Running atau Closed.
func (s *Session) Start(ctx context.Context) error {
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

	for i := 0; i < s.maxWorkers; i++ {
		s.wg.Add(1)
		go s.worker()
	}
	return nil
}

// worker memproses item pekerja dari reqCh hingga stopping ditutup atau reqCh
// ditutup.
func (s *Session) worker() {
	defer s.wg.Done()
	for {
		select {
		case <-s.stopping:
			// Selesaikan pekerjaan yang sudah diterima dan terantre
			// sebelum keluar: berhenti memilih stopping secara acak
			// terhadap reqCh yang siap akan menghilangkan pekerjaan
			// secara senyap dan pemanggilnya menggantung selamanya.
			for {
				select {
				case work, ok := <-s.reqCh:
					if !ok {
						return
					}
					work()
				default:
					return
				}
			}
		case work, ok := <-s.reqCh:
			if !ok {
				return
			}
			work()
		}
	}
}

// Stop menghentikan penerimaan permintaan baru tetapi menyelesaikan permintaan
// yang sedang berjalan. Mengubah status ke Stopped. Tidak aman memanggil Stop
// pada sesi yang belum Running atau sudah Closed.
func (s *Session) Stop() error {
	s.mu.Lock()
	if s.status != SessionStatusRunning {
		status := s.status
		s.mu.Unlock()
		return fmt.Errorf("%w: sesi tidak sedang berjalan, status saat ini %s", errs.ErrInvalidState, status)
	}
	s.status = SessionStatusStopped
	close(s.stopping)
	s.mu.Unlock()

	s.wg.Wait()
	return nil
}

// Close menutup sesi, membatalkan permintaan yang sedang berjalan, dan menunggu
// semua pekerja berhenti. Idempotent: memanggil Close lebih dari sekali aman.
func (s *Session) Close() error {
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
		// Sudah ditutup oleh Stop
	default:
		close(s.stopping)
	}

	s.wg.Wait()
	close(s.done)
	return nil
}

// Submit mengajukan satu permintaan inferensi dan mengembalikan saluran hasil.
// Permintaan akan ditolak jika sesi tidak Running, antrean penuh, atau konteks
// pembatalan aktif.
func (s *Session) Submit(ctx context.Context, input any) (<-chan *Result, error) {
	if ctx == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	// Pemeriksaan status, pencatatan statistik, dan upaya enqueue
	// dilakukan dalam satu pegangan s.mu (bug-hunt D1): Stop mengubah
	// status dan menutup stopping juga di bawah mu, sehingga
	// enqueue yang berhasil selalu mendahului penutupan stopping
	// dan pasti ditemukan drain worker. Select di bawah seluruhnya
	// non-blokir (ada cabang default), jadi memegang mu selama
	// select tidak dapat deadlock.
	s.mu.Lock()
	if s.status != SessionStatusRunning {
		status := s.status
		s.mu.Unlock()
		return nil, fmt.Errorf("%w: sesi tidak sedang berjalan, status saat ini %s", errs.ErrInvalidState, status)
	}
	id := s.nextID.Add(1)
	s.stats.RequestsSubmitted++
	s.stats.ActiveRequests++

	resultCh := make(chan *Result, 1)

	work := func() {
		// Periksa pembatalan konteks sebelum memulai inferensi.
		if err := ctx.Err(); err != nil {
			s.mu.Lock()
			s.stats.ActiveRequests--
			s.mu.Unlock()
			resultCh <- &Result{ID: id, Err: err}
			return
		}

		data, inferErr := s.infer(ctx, input)
		if inferErr != nil {
			s.mu.Lock()
			s.stats.RequestsFailed++
			s.mu.Unlock()
			s.mu.Lock()
			s.stats.ActiveRequests--
			s.mu.Unlock()
			resultCh <- &Result{ID: id, Err: inferErr}
			return
		}

		s.mu.Lock()
		s.stats.RequestsCompleted++
		s.mu.Unlock()
		s.mu.Lock()
		s.stats.ActiveRequests--
		s.mu.Unlock()
		resultCh <- &Result{ID: id, Data: data, Err: nil}
	}

	// Coba kirim pekerja ke antrean (non-blokir); hormati pembatalan dan stopping.
	// s.mu masih dipegang dari pemeriksaan status di atas.
	select {
	case s.reqCh <- work:
		s.mu.Unlock()
		return resultCh, nil
	default:
		s.stats.ActiveRequests--
		s.stats.RequestsRejected++
		s.mu.Unlock()
		return nil, fmt.Errorf("%w: antrean sesi penuh", errs.ErrInvalidState)
	case <-ctx.Done():
		s.stats.ActiveRequests--
		s.mu.Unlock()
		return nil, ctx.Err()
	case <-s.stopping:
		s.stats.ActiveRequests--
		s.stats.RequestsRejected++
		s.mu.Unlock()
		return nil, fmt.Errorf("%w: sesi sedang berhenti", errs.ErrInvalidState)
	}
}

// Status mengembalikan status siklus hidup sesi saat ini.
func (s *Session) Status() SessionStatus {
	if s == nil {
		return SessionStatusNew
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.status
}

// Stats mengembalikan salinan statistik sesi.
func (s *Session) Stats() SessionStats {
	if s == nil {
		return SessionStats{}
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return SessionStats{
		RequestsSubmitted: s.stats.RequestsSubmitted,
		RequestsCompleted: s.stats.RequestsCompleted,
		RequestsFailed:    s.stats.RequestsFailed,
		RequestsRejected:  s.stats.RequestsRejected,
		ActiveRequests:    s.stats.ActiveRequests,
	}
}

// IsRunning mengembalikan true jika sesi dalam status Running.
func (s *Session) IsRunning() bool {
	return s.Status() == SessionStatusRunning
}
