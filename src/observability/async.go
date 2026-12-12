package observability

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// OverflowPolicy menentukan perilaku Emit saat antrean async penuh.
type OverflowPolicy int

const (
	// OverflowDropNewest membuang record baru (default): Emit tidak
	// pernah memblokir pemanggil karena sink yang lambat.
	OverflowDropNewest OverflowPolicy = iota
	// OverflowDeliverSync menyerahkan record ke sink berikutnya pada
	// goroutine pemanggil sebagai fallback sinkron. Hanya aman untuk
	// sink yang cepat dan tidak memblokir; sink lambat akan menekan
	// pemanggil.
	OverflowDeliverSync
)

// String mengembalikan nama kebijakan; nilai tak dikenal "unknown".
func (p OverflowPolicy) String() string {
	switch p {
	case OverflowDropNewest:
		return "drop_newest"
	case OverflowDeliverSync:
		return "deliver_sync"
	default:
		return "unknown"
	}
}

// AsyncSinkConfig mengontrol sink asinkron berbatas.
type AsyncSinkConfig struct {
	// Capacity adalah jumlah record antrean maksimum yang boleh
	// tertahan. Nol berarti mode sinkron penuh (setiap Emit langsung
	// memanggil sink berikutnya pada goroutine pemanggil).
	Capacity int
	// MaxAge membuang record yang menunggu lebih lama dari ini sebelum
	// dikirim (retensi waktu antrean). Nol berarti tanpa batas umur;
	// Capacity tetap membatasi jumlah.
	MaxAge time.Duration
	// OnFull adalah kebijakan saat antrean penuh (default DropNewest).
	OnFull OverflowPolicy
	// Now adalah sumber waktu (default time.Now).
	Now func() time.Time
}

type queuedLog struct {
	record     LogRecord
	enqueuedAt time.Time
}

// AsyncSink mengirim record melalui antrean berbatas ke goroutine
// pengiriman khusus. Emit (dengan Capacity>0) tidak pernah memblokir
// pemanggil dan tidak pernah mengembalikan error pengiriman: kegagalan,
// panic sink, kedaluwarsa, dan penolakan antrean hanya terhitung di
// Stats. Record diredaksi saat Emit, sebelum antrean, sehingga record
// tertahan di memori tidak pernah memuat payload mentah.
type AsyncSink struct {
	next     LogSink
	capacity int
	maxAge   time.Duration
	onFull   OverflowPolicy
	nowFn    func() time.Time

	queue      chan queuedLog
	workerDone chan struct{}

	mu        sync.RWMutex
	closed    bool
	closeOnce sync.Once
	closeErr  error

	enqueued  atomic.Uint64
	delivered atomic.Uint64
	dropped   atomic.Uint64
	expired   atomic.Uint64
	failed    atomic.Uint64
	panics    atomic.Uint64
	rejected  atomic.Uint64
}

// maxAsyncSinkCapacity adalah batas keras antrean async: channel sebesar
// Capacity dialokasikan langsung saat konstruksi, sehingga Capacity tak
// terbatas (mis. 1<<60) akan panic/OOM sebelum sink dipakai.
const maxAsyncSinkCapacity = 100000

// NewAsyncSink membuat sink asinkron (atau sinkron bila Capacity==0)
// yang meneruskan ke next. Next nil ditolak eksplisit; gunakan
// NopLogSink untuk membuang secara sadar.
func NewAsyncSink(next LogSink, cfg AsyncSinkConfig) (*AsyncSink, error) {
	if next == nil {
		return nil, fmt.Errorf("%w: nil next log sink", errs.ErrInvalidArgument)
	}
	if cfg.Capacity < 0 {
		return nil, fmt.Errorf("%w: async log capacity must not be negative", errs.ErrInvalidArgument)
	}
	if cfg.Capacity > maxAsyncSinkCapacity {
		return nil, fmt.Errorf("%w: async log capacity %d exceeds limit %d", errs.ErrInvalidArgument, cfg.Capacity, maxAsyncSinkCapacity)
	}
	if cfg.MaxAge < 0 {
		return nil, fmt.Errorf("%w: async log max age must not be negative", errs.ErrInvalidArgument)
	}
	switch cfg.OnFull {
	case OverflowDropNewest, OverflowDeliverSync:
	default:
		return nil, fmt.Errorf("%w: unknown async log overflow policy", errs.ErrInvalidArgument)
	}
	nowFn := cfg.Now
	if nowFn == nil {
		nowFn = time.Now
	}
	s := &AsyncSink{
		next:     next,
		capacity: cfg.Capacity,
		maxAge:   cfg.MaxAge,
		onFull:   cfg.OnFull,
		nowFn:    nowFn,
	}
	if cfg.Capacity > 0 {
		s.queue = make(chan queuedLog, cfg.Capacity)
		s.workerDone = make(chan struct{})
		go s.run()
	}
	return s, nil
}

func (s *AsyncSink) run() {
	defer close(s.workerDone)
	for queued := range s.queue {
		if s.maxAge > 0 && s.nowFn().Sub(queued.enqueuedAt) > s.maxAge {
			s.expired.Add(1)
			continue
		}
		s.deliver(queued.record)
	}
}

// deliver memanggil sink berikutnya dengan pengaman panic: panic sink
// terhitung sebagai kegagalan dan tidak pernah merambat ke worker atau
// pemanggil.
func (s *AsyncSink) deliver(record LogRecord) {
	defer func() {
		if recover() != nil {
			s.panics.Add(1)
			s.failed.Add(1)
		}
	}()
	if err := s.next.Emit(record); err != nil {
		s.failed.Add(1)
		return
	}
	s.delivered.Add(1)
}

// Emit mengimplementasikan LogSink. Selalu mengembalikan nil: kegagalan
// terhitung di Stats, bukan dikembalikan, agar jalur request tidak pernah
// gagal karena logging. Pengecualian: record tidak valid juga dibuang
// senyap (Rejected).
func (s *AsyncSink) Emit(record LogRecord) error {
	if s == nil {
		return nil
	}
	redacted, err := redactRecordWithClock(record, s.nowFn())
	if err != nil {
		s.rejected.Add(1)
		return nil
	}
	if s.capacity == 0 {
		s.mu.RLock()
		closed := s.closed
		s.mu.RUnlock()
		if closed {
			s.dropped.Add(1)
			return nil
		}
		s.deliver(redacted)
		return nil
	}
	s.mu.RLock()
	if s.closed {
		s.mu.RUnlock()
		s.dropped.Add(1)
		return nil
	}
	select {
	case s.queue <- queuedLog{record: redacted, enqueuedAt: s.nowFn()}:
		s.enqueued.Add(1)
		s.mu.RUnlock()
		return nil
	default:
		s.mu.RUnlock()
		if s.onFull == OverflowDeliverSync {
			s.deliver(redacted)
		} else {
			s.dropped.Add(1)
		}
		return nil
	}
}

// LogSinkStats adalah hitungan sink asinkron.
type LogSinkStats struct {
	Enqueued  uint64 `json:"enqueued"`
	Delivered uint64 `json:"delivered"`
	Dropped   uint64 `json:"dropped"`
	Expired   uint64 `json:"expired"`
	Failed    uint64 `json:"failed"`
	Panics    uint64 `json:"panics"`
	Rejected  uint64 `json:"rejected"`
}

// Stats mengembalikan statistik sink saat ini.
func (s *AsyncSink) Stats() LogSinkStats {
	if s == nil {
		return LogSinkStats{}
	}
	return LogSinkStats{
		Enqueued:  s.enqueued.Load(),
		Delivered: s.delivered.Load(),
		Dropped:   s.dropped.Load(),
		Expired:   s.expired.Load(),
		Failed:    s.failed.Load(),
		Panics:    s.panics.Load(),
		Rejected:  s.rejected.Load(),
	}
}

// Close menghentikan penerimaan record baru lalu menguras antrean sampai
// kosong atau ctx pemanggil selesai. Setiap pemanggil konkuren
// menghormati ctx-nya sendiri; bila ctx selesai lebih dulu, record yang
// tersisa tetap dikirimkan oleh worker di latar belakang sampai antrean
// habis, dan error ctx pertama dicatat untuk pemanggil berikutnya yang
// mengamati penyelesaian. Close idempoten dan aman dipanggil konkuren.
// Pada mode sinkron (Capacity==0) Close hanya menandai tertutup.
func (s *AsyncSink) Close(ctx context.Context) error {
	if s == nil {
		return nil
	}
	if ctx == nil {
		return fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	// Inisiasi penutupan (tandai tertutup + tutup antrean) hanya
	// sekali; penungguan penyelesaian dilakukan di luar Once agar
	// setiap pemanggil Close menghormati ctx-nya sendiri dan tidak
	// terblokir mengikuti pemanggil pertama tanpa batas.
	s.closeOnce.Do(func() {
		s.mu.Lock()
		s.closed = true
		if s.queue != nil {
			close(s.queue)
		}
		s.mu.Unlock()
	})
	if s.workerDone == nil {
		return s.closeErr
	}
	select {
	case <-s.workerDone:
		s.mu.Lock()
		defer s.mu.Unlock()
		return s.closeErr
	case <-ctx.Done():
		s.mu.Lock()
		if s.closeErr == nil {
			s.closeErr = ctx.Err()
		}
		s.mu.Unlock()
		return ctx.Err()
	}
}

var _ LogSink = (*AsyncSink)(nil)
var _ LogSink = (*JSONSink)(nil)
var _ LogSink = SlogSink{}
var _ LogSink = SyncSink{}
