package observability

import (
	"fmt"
	"log/slog"
	"sync/atomic"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// Level adalah tingkat keparahan log terstruktur. Himpunan tertutup dan
// selaras dengan EventLevel pada paket distributed.
type Level string

const (
	LevelDebug Level = "debug"
	LevelInfo  Level = "info"
	LevelWarn  Level = "warn"
	LevelError Level = "error"
)

// Valid melaporkan level termasuk himpunan tertutup di atas.
func (l Level) Valid() bool {
	switch l {
	case LevelDebug, LevelInfo, LevelWarn, LevelError:
		return true
	default:
		return false
	}
}

// String mengembalikan nilai level; nilai tak dikenal dilaporkan "unknown".
func (l Level) String() string {
	if l.Valid() {
		return string(l)
	}
	return "unknown"
}

func (l Level) priority() int {
	switch l {
	case LevelInfo:
		return 1
	case LevelWarn:
		return 2
	case LevelError:
		return 3
	default:
		return 0
	}
}

func (l Level) slogLevel() slog.Level {
	switch l {
	case LevelDebug:
		return slog.LevelDebug
	case LevelWarn:
		return slog.LevelWarn
	case LevelError:
		return slog.LevelError
	default:
		return slog.LevelInfo
	}
}

// LevelForOutcome adalah konvensi keparahan bersama untuk event dan span:
// kegagalan akibat klien (argument/not-found/unauthorized/conflict/
// unsupported) adalah warn, kegagalan internal/sumber daya/unavailable
// adalah error, cancelled/paused adalah warn, dan lifecycle biasa adalah
// debug. Audit operasi yang berhasil memakai info secara eksplisit di
// pemanggil, bukan lewat helper ini.
func LevelForOutcome(phase Phase, category ErrorCategory) Level {
	switch phase {
	case PhaseError:
		switch category {
		case ErrorCategoryInvalidArgument, ErrorCategoryNotFound,
			ErrorCategoryUnauthorized, ErrorCategoryConflict,
			ErrorCategoryUnsupported:
			return LevelWarn
		default:
			return LevelError
		}
	case PhaseCancelled, PhasePaused:
		return LevelWarn
	default:
		return LevelDebug
	}
}

// LogRecord adalah satu record log terstruktur. Message adalah nama event
// stabil (token terbatas, bukan kalimat bebas), konteks error hanya
// kategori stabil — field Error tidak pernah diserialisasi dan selalu
// dibersihkan RedactRecord sebelum mencapai sink mana pun. Fields hanya
// boleh berisi skalar aman setelah redaksi; lihat RedactRecord.
type LogRecord struct {
	Time          time.Time      `json:"time"`
	Level         Level          `json:"level"`
	Message       string         `json:"msg"`
	Component     string         `json:"component,omitempty"`
	Stage         Stage          `json:"stage,omitempty"`
	Phase         Phase          `json:"phase,omitempty"`
	Correlation   Correlation    `json:"correlation,omitempty"`
	Trace         TraceContext   `json:"trace,omitempty"`
	ErrorCategory ErrorCategory  `json:"error_category,omitempty"`
	DurationMS    int64          `json:"duration_ms,omitempty"`
	Fields        map[string]any `json:"fields,omitempty"`
	// Error adalah konteks error asal untuk klasifikasi. Nilai ini tidak
	// pernah ditulis ke log dalam bentuk teks: RedactRecord menggantinya
	// dengan ErrorCategory dan mengosongkannya.
	Error error `json:"-"`
}

// LogRecordFromEvent mengubah Event lifecycle yang sudah tervalidasi
// menjadi record log dengan level menurut LevelForOutcome.
func LogRecordFromEvent(ev Event) (LogRecord, error) {
	if err := ev.Validate(); err != nil {
		return LogRecord{}, err
	}
	return LogRecord{
		Time:          ev.Time,
		Level:         LevelForOutcome(ev.Phase, ev.ErrorCategory),
		Message:       string(ev.Stage),
		Stage:         ev.Stage,
		Phase:         ev.Phase,
		Correlation:   ev.Correlation,
		Trace:         ev.Trace,
		ErrorCategory: ev.ErrorCategory,
	}, nil
}

// LogRecordFromSpan mengubah SpanRecord selesai menjadi record log.
// Durasi dikonversi ke milidetik penuh (resolusi field duration_ms pada
// kontrak log yang berlaku).
func LogRecordFromSpan(rec SpanRecord) (LogRecord, error) {
	if err := rec.Validate(); err != nil {
		return LogRecord{}, err
	}
	return LogRecord{
		Time:          rec.EndedAt,
		Level:         LevelForOutcome(rec.Phase, rec.ErrorCategory),
		Message:       string(rec.Stage),
		Stage:         rec.Stage,
		Phase:         rec.Phase,
		Correlation:   rec.Correlation,
		Trace:         rec.Trace,
		ErrorCategory: rec.ErrorCategory,
		DurationMS:    rec.Duration.Milliseconds(),
	}, nil
}

// Logger adalah facade pencatatan yang aman untuk jalur request: Log
// tidak pernah mengembalikan error, tidak pernah panik karena sink atau
// record rusak, dan membuang record tidak valid (terhitung di Stats).
// Logger nil atau Sink nil adalah no-op.
type Logger struct {
	// Sink menerima record yang sudah diredaksi. Nil berarti no-op.
	Sink LogSink
	// MinLevel membuang record di bawah tingkat ini. Kosong berarti
	// menerima semua level valid.
	MinLevel Level
	// Now adalah sumber waktu untuk record tanpa Time (default time.Now).
	Now func() time.Time

	rejected   atomic.Uint64
	sinkErrors atomic.Uint64
}

// NewLogger membuat Logger dengan sink dan level minimum tervalidasi.
func NewLogger(sink LogSink, minLevel Level) (*Logger, error) {
	if sink == nil {
		return nil, fmt.Errorf("%w: nil log sink", errs.ErrInvalidArgument)
	}
	if minLevel != "" && !minLevel.Valid() {
		return nil, fmt.Errorf("%w: unknown minimum log level", errs.ErrInvalidArgument)
	}
	return &Logger{Sink: sink, MinLevel: minLevel}, nil
}

func (l *Logger) now() time.Time {
	if l != nil && l.Now != nil {
		return l.Now()
	}
	return time.Now()
}

// Log meredaksi lalu mengirim satu record ke sink. Kegagalan validasi
// membuang record; kegagalan sink hanya terhitung. Pemanggilan sink
// terjadi pada goroutine pemanggil untuk sink sinkron — gunakan
// AsyncSink sebagai Sink bila pengiriman tidak boleh menekan request.
func (l *Logger) Log(record LogRecord) {
	if l == nil || l.Sink == nil {
		return
	}
	defer func() {
		if recover() != nil {
			l.sinkErrors.Add(1)
		}
	}()
	redacted, err := redactRecordWithClock(record, l.now())
	if err != nil {
		l.rejected.Add(1)
		return
	}
	if redacted.Level.priority() < l.MinLevel.priority() {
		return
	}
	if err := l.Sink.Emit(redacted); err != nil {
		l.sinkErrors.Add(1)
	}
}

// LogEvent mengubah Event lifecycle menjadi record log dan mencatatnya.
func (l *Logger) LogEvent(ev Event) {
	if l == nil {
		return
	}
	record, err := LogRecordFromEvent(ev)
	if err != nil {
		l.rejected.Add(1)
		return
	}
	l.Log(record)
}

// LogSpan mengubah SpanRecord selesai menjadi record log dan mencatatnya.
func (l *Logger) LogSpan(rec SpanRecord) {
	if l == nil {
		return
	}
	record, err := LogRecordFromSpan(rec)
	if err != nil {
		l.rejected.Add(1)
		return
	}
	l.Log(record)
}

// LoggerStats adalah hitungan penolakan Logger.
type LoggerStats struct {
	Rejected   uint64 `json:"rejected"`
	SinkErrors uint64 `json:"sink_errors"`
}

// Stats mengembalikan statistik penolakan logger.
func (l *Logger) Stats() LoggerStats {
	if l == nil {
		return LoggerStats{}
	}
	return LoggerStats{Rejected: l.rejected.Load(), SinkErrors: l.sinkErrors.Load()}
}

// SpanLogRecorder adalah jembatan SpanRecorder -> Logger: setiap span
// selesai menjadi satu record log teredaksi. Kegagalan konversi membuang
// span secara senyap (recorder tidak boleh mengganggu request).
type SpanLogRecorder struct {
	Logger *Logger
}

// RecordSpan mengimplementasikan SpanRecorder.
func (r *SpanLogRecorder) RecordSpan(rec SpanRecord) {
	if r == nil || r.Logger == nil {
		return
	}
	r.Logger.LogSpan(rec)
}

var _ SpanRecorder = (*SpanLogRecorder)(nil)
