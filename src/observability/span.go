package observability

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// SpanRecord adalah satu span selesai yang bebas payload: stage, konteks
// trace dan korelasi, waktu mulai/selesai, durasi terukur, hasil akhir,
// kategori error, dan deadline konteks induk. Tidak ada field teks bebas
// sehingga prompt, dokumen, dan payload tool tidak dapat terbawa.
type SpanRecord struct {
	Stage            Stage         `json:"stage"`
	Phase            Phase         `json:"phase"`
	Trace            TraceContext  `json:"trace"`
	Correlation      Correlation   `json:"correlation"`
	StartedAt        time.Time     `json:"started_at"`
	EndedAt          time.Time     `json:"ended_at"`
	Duration         time.Duration `json:"duration"`
	ErrorCategory    ErrorCategory `json:"error_category,omitempty"`
	HasDeadline      bool          `json:"has_deadline,omitempty"`
	Deadline         time.Time     `json:"deadline,omitempty"`
	DeadlineExceeded bool          `json:"deadline_exceeded,omitempty"`
}

// Validate memeriksa record konsisten untuk dicatat/diteruskan: stage dan
// phase dikenal, waktu terisi dan tidak mundur, korelasi dan trace valid,
// serta kategori error sesuai phase.
func (r SpanRecord) Validate() error {
	if !r.Stage.Valid() {
		return fmt.Errorf("%w: unknown span stage", errs.ErrInvalidArgument)
	}
	if !r.Phase.Valid() {
		return fmt.Errorf("%w: unknown span phase", errs.ErrInvalidArgument)
	}
	if r.StartedAt.IsZero() || r.EndedAt.IsZero() || r.EndedAt.Before(r.StartedAt) {
		return fmt.Errorf("%w: span times are missing or reversed", errs.ErrInvalidArgument)
	}
	if r.Duration < 0 {
		return fmt.Errorf("%w: span duration must not be negative", errs.ErrInvalidArgument)
	}
	if err := r.Correlation.Validate(); err != nil {
		return err
	}
	if err := r.Trace.Validate(); err != nil {
		return err
	}
	if r.Phase == PhaseError || r.Phase == PhaseCancelled {
		if r.ErrorCategory == ErrorCategoryNone || r.ErrorCategory == "" || !r.ErrorCategory.Valid() {
			return fmt.Errorf("%w: failed span requires a classified error category", errs.ErrInvalidArgument)
		}
	} else if r.ErrorCategory != "" && r.ErrorCategory != ErrorCategoryNone {
		return fmt.Errorf("%w: successful span must not carry an error category", errs.ErrInvalidArgument)
	}
	return nil
}

// SpanRecorder menerima span selesai. Implementasi tidak boleh memblokir
// secara tak terbatas: pemanggilan terjadi pada jalur request, dan
// recorder yang penuh harus membuang (drop) alih-alih menekan eksekusi.
type SpanRecorder interface {
	RecordSpan(record SpanRecord)
}

// SpanRecorderFunc mengadaptasi fungsi menjadi SpanRecorder.
type SpanRecorderFunc func(record SpanRecord)

// RecordSpan mengimplementasikan SpanRecorder.
func (f SpanRecorderFunc) RecordSpan(record SpanRecord) {
	if f != nil {
		f(record)
	}
}

// NopSpanRecorder membuang semua span.
type NopSpanRecorder struct{}

// RecordSpan mengimplementasikan SpanRecorder dengan no-op.
func (NopSpanRecorder) RecordSpan(SpanRecord) {}

// MemoryRecorder adalah recorder in-process berbatas untuk inspeksi lokal
// dan pengujian: menyimpan hingga kapasitas span terbaru dalam ring
// buffer, span terlama terbuang saat penuh. Nilai nol membuang semua span
// (dropped bertambah); gunakan NewMemoryRecorder.
type MemoryRecorder struct {
	mu       sync.Mutex
	capacity int
	records  []SpanRecord
	next     int
	stored   int
	dropped  uint64
}

// hardMaxSpanCapacity adalah batas keras kapasitas recorder lokal.
const hardMaxSpanCapacity = 100000

// NewMemoryRecorder membuat recorder dengan kapasitas simpanan persis.
func NewMemoryRecorder(capacity int) (*MemoryRecorder, error) {
	if capacity < 1 || capacity > hardMaxSpanCapacity {
		return nil, fmt.Errorf("%w: span recorder capacity must be between 1 and %d", errs.ErrInvalidArgument, hardMaxSpanCapacity)
	}
	return &MemoryRecorder{capacity: capacity, records: make([]SpanRecord, capacity)}, nil
}

// RecordSpan mengimplementasikan SpanRecorder dengan ring buffer berbatas.
func (r *MemoryRecorder) RecordSpan(record SpanRecord) {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.capacity == 0 {
		r.dropped++
		return
	}
	r.records[r.next] = record
	r.next = (r.next + 1) % r.capacity
	if r.stored < r.capacity {
		r.stored++
	} else {
		r.dropped++
	}
}

// Snapshot mengembalikan salinan span tersimpan dari terlama ke terbaru
// (urutan penyelesaian).
func (r *MemoryRecorder) Snapshot() []SpanRecord {
	out := []SpanRecord{}
	if r == nil {
		return out
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.stored == 0 {
		return out
	}
	start := (r.next - r.stored + r.capacity) % r.capacity
	for i := 0; i < r.stored; i++ {
		out = append(out, r.records[(start+i)%r.capacity])
	}
	return out
}

// RecorderStats adalah ringkasan recorder: kapasitas, isi, dan buangan.
type RecorderStats struct {
	Capacity int    `json:"capacity"`
	Stored   int    `json:"stored"`
	Dropped  uint64 `json:"dropped"`
}

// Stats mengembalikan statistik recorder saat ini.
func (r *MemoryRecorder) Stats() RecorderStats {
	if r == nil {
		return RecorderStats{}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return RecorderStats{Capacity: r.capacity, Stored: r.stored, Dropped: r.dropped}
}

// SamplingSpanRecorder membungkus recorder lain dan hanya meneruskan
// span yang trace context-nya sampled; span unsampled terbuang
// (terhitung). Pasang ini bila volume span perlu dikendalikan oleh
// keputusan sampling hulu (misalnya flag traceparent dari pemanggil)
// alih-alih oleh recorder lokal.
type SamplingSpanRecorder struct {
	Next    SpanRecorder
	dropped atomic.Uint64
}

// RecordSpan mengimplementasikan SpanRecorder.
func (r *SamplingSpanRecorder) RecordSpan(rec SpanRecord) {
	if r == nil {
		return
	}
	if !rec.Trace.Sampled {
		r.dropped.Add(1)
		return
	}
	if r.Next != nil {
		r.Next.RecordSpan(rec)
	}
}

// SamplingStats adalah hitungan recorder sampling.
type SamplingStats struct {
	Dropped uint64 `json:"dropped"`
}

// Stats mengembalikan statistik sampling saat ini.
func (r *SamplingSpanRecorder) Stats() SamplingStats {
	if r == nil {
		return SamplingStats{}
	}
	return SamplingStats{Dropped: r.dropped.Load()}
}

var _ SpanRecorder = (*SamplingSpanRecorder)(nil)

// Tracer memulai span anak dari konteks. Tracer nil tetap mempropagasikan
// konteks trace (tanpa merekam), sehingga kode instrumentasi aman
// dipanggil dengan tracer opsional yang belum dipasang. Perekaman adalah
// keputusan recorder yang dipasang pemanggil; flag sampled trace context
// diteruskan apa adanya. Referensi sampling per-span tersedia lewat
// SamplingSpanRecorder bila pemanggil ingin menegakkan flag tersebut.
type Tracer struct {
	Recorder SpanRecorder
	// Now adalah sumber waktu span (default time.Now). Pengujian dapat
	// menginjeksikan jam deterministik yang aman untuk konkurensi.
	Now func() time.Time

	panics atomic.Uint64
}

// Panics mengembalikan jumlah panic recorder yang dipulihkan tracer.
// Panic recorder tidak pernah merambat ke kode yang diinstrumentasi:
// telemetri yang gagal tidak boleh menjatuhkan eksekusi model.
func (t *Tracer) Panics() uint64 {
	if t == nil {
		return 0
	}
	return t.panics.Load()
}

// NewTracer membuat tracer dengan recorder yang diberikan (boleh nil
// untuk propagasi saja).
func NewTracer(recorder SpanRecorder) *Tracer {
	return &Tracer{Recorder: recorder}
}

func (t *Tracer) now() time.Time {
	if t != nil && t.Now != nil {
		return t.Now()
	}
	return time.Now()
}

// Span adalah pegangan satu span berjalan. End wajib dipanggil sekali
// (keadaan setelah End pertama adalah abaikan panggilan berikutnya).
type Span struct {
	tracer      *Tracer
	ctx         context.Context
	stage       Stage
	trace       TraceContext
	correlation Correlation
	startedAt   time.Time
	deadline    time.Time
	hasDeadline bool
	noop        bool
	ended       atomic.Bool
}

// Start memulai span anak untuk stage dari konteks ctx dan mengembalikan
// konteks anak berisi trace context span ini. Bila konteks belum memiliki
// trace context, akar baru dibuat dengan sampled=false; pemanggil yang
// ingin sampled mengisi trace context terlebih dahulu via
// WithTraceContext. Stage tidak valid menghasilkan span no-op yang tetap
// mengembalikan konteks yang dapat dipakai.
func (t *Tracer) Start(ctx context.Context, stage Stage) (context.Context, *Span) {
	if ctx == nil {
		ctx = context.Background()
	}
	noop := &Span{tracer: t, ctx: ctx, stage: stage, noop: true}
	if !stage.Valid() {
		return ctx, noop
	}
	parent := TraceContextFromContext(ctx)
	var tc TraceContext
	var err error
	if parent.IsZero() {
		tc, err = NewTraceContext(false)
	} else {
		tc, err = parent.Child()
	}
	if err != nil {
		return ctx, noop
	}
	deadline, hasDeadline := ctx.Deadline()
	span := &Span{
		tracer:      t,
		ctx:         ctx,
		stage:       stage,
		trace:       tc,
		correlation: CorrelationFromContext(ctx),
		startedAt:   t.now(),
		deadline:    deadline,
		hasDeadline: hasDeadline,
	}
	childCtx, werr := WithTraceContext(ctx, tc)
	if werr != nil {
		return ctx, noop
	}
	return childCtx, span
}

// Stage mengembalikan stage span.
func (s *Span) Stage() Stage {
	if s == nil {
		return ""
	}
	return s.stage
}

// Trace mengembalikan trace context span.
func (s *Span) Trace() TraceContext {
	if s == nil {
		return TraceContext{}
	}
	return s.trace
}

// End menyelesaikan span dengan error penyebab (nil bila sukses) dan
// merekamnya ke recorder tracer. Bila err nil tetapi konteks induk telah
// dibatalkan, hasil akhir dicatat sebagai cancelled. End idempoten dan
// aman pada span nil.
func (s *Span) End(err error) {
	s.finish(err, ErrorCategoryNone, false)
}

// EndWithCategory seperti End, tetapi kategori dicatat dari pemetaan
// paket pemilik atas sentinel khasnya (misalnya unauthorized pada
// gateway atau policy-denied pada workflow) ke taksonomi tertutup yang
// sama. Kategori kosong/none/tidak valid berarti turunan dari Classify
// seperti End biasa. Teks error tetap tidak pernah dicatat.
func (s *Span) EndWithCategory(err error, category ErrorCategory) {
	s.finish(err, category, category.Valid() && category != ErrorCategoryNone)
}

func (s *Span) finish(err error, category ErrorCategory, useCategory bool) {
	if s == nil || !s.ended.CompareAndSwap(false, true) {
		return
	}
	if s.noop || !s.stage.Valid() {
		return
	}
	if s.tracer == nil || s.tracer.Recorder == nil {
		return
	}
	effective := err
	if effective == nil && s.ctx != nil {
		effective = s.ctx.Err()
	}
	endedAt := s.tracer.now()
	if endedAt.Before(s.startedAt) {
		endedAt = s.startedAt
	}
	record := SpanRecord{
		Stage:       s.stage,
		Trace:       s.trace,
		Correlation: s.correlation,
		StartedAt:   s.startedAt,
		EndedAt:     endedAt,
		HasDeadline: s.hasDeadline,
		Deadline:    s.deadline,
	}
	if d := endedAt.Sub(s.startedAt); d > 0 {
		record.Duration = d
	}
	switch {
	case effective == nil:
		record.Phase = PhaseFinish
		record.ErrorCategory = ErrorCategoryNone
	case errors.Is(effective, context.Canceled):
		record.Phase = PhaseCancelled
		record.ErrorCategory = ErrorCategoryCancelled
		if useCategory {
			record.ErrorCategory = category
		}
	default:
		record.Phase = PhaseError
		record.ErrorCategory = Classify(effective)
		if useCategory {
			record.ErrorCategory = category
		}
		if errors.Is(effective, context.DeadlineExceeded) {
			record.DeadlineExceeded = true
		}
	}
	s.record(record)
}

// record memanggil recorder dengan pengaman panic terhitung.
func (s *Span) record(rec SpanRecord) {
	defer func() {
		if recover() != nil {
			s.tracer.panics.Add(1)
		}
	}()
	s.tracer.Recorder.RecordSpan(rec)
}
