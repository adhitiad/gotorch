package inspect

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/memory"
	"github.com/adhitiad/gotorch/src/scheduler"
)

// MaxCorrelationIDLength membatasi panjang correlation ID yang diterima
// diagnostic dan konteks. Nilai lebih panjang ditolak sebelum masuk log.
const MaxCorrelationIDLength = 128

type correlationIDKey struct{}

// ValidateCorrelationID memeriksa correlation ID untuk dipakai pada field log
// terstruktur. String kosong valid dan berarti tidak ada korelasi. Karakter
// kontrol dan DEL ditolak karena dapat memalsukan baris log (log injection).
func ValidateCorrelationID(id string) error {
	if id == "" {
		return nil
	}
	if len(id) > MaxCorrelationIDLength {
		return fmt.Errorf("%w: correlation ID exceeds %d bytes", errs.ErrInvalidArgument, MaxCorrelationIDLength)
	}
	if strings.TrimSpace(id) != id {
		return fmt.Errorf("%w: correlation ID has leading or trailing space", errs.ErrInvalidArgument)
	}
	for _, r := range id {
		if r < 0x20 || r == 0x7f {
			return fmt.Errorf("%w: correlation ID contains control character", errs.ErrInvalidArgument)
		}
	}
	return nil
}

// NewCorrelationID membuat correlation ID acak 128-bit dalam bentuk heksadesimal.
func NewCorrelationID() (string, error) {
	var buf [16]byte
	if _, err := rand.Read(buf[:]); err != nil {
		return "", fmt.Errorf("generate correlation ID: %w", err)
	}
	return hex.EncodeToString(buf[:]), nil
}

// WithCorrelationID menyimpan correlation ID yang sudah divalidasi ke konteks.
func WithCorrelationID(ctx context.Context, id string) (context.Context, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := ValidateCorrelationID(id); err != nil {
		return nil, err
	}
	if id == "" {
		return nil, fmt.Errorf("%w: empty correlation ID", errs.ErrInvalidArgument)
	}
	return context.WithValue(ctx, correlationIDKey{}, id), nil
}

// CorrelationIDFromContext mengembalikan correlation ID dari konteks, atau
// string kosong bila tidak ada.
func CorrelationIDFromContext(ctx context.Context) string {
	if ctx == nil {
		return ""
	}
	id, _ := ctx.Value(correlationIDKey{}).(string)
	return id
}

// SchedulerSnapshot adalah ringkasan operasional scheduler tanpa payload task.
type SchedulerSnapshot struct {
	Workers       int    `json:"workers"`
	QueueCapacity int    `json:"queue_capacity"`
	Queued        int    `json:"queued"`
	Running       int    `json:"running"`
	Submitted     uint64 `json:"submitted"`
	Completed     uint64 `json:"completed"`
	Failed        uint64 `json:"failed"`
	Panics        uint64 `json:"panics"`
	Canceled      uint64 `json:"canceled"`
	Closed        bool   `json:"closed"`
}

// MemorySnapshot adalah ringkasan penggunaan memory.Pool tanpa isi buffer.
type MemorySnapshot struct {
	ActiveBytes    int64  `json:"active_bytes"`
	AllocatedBytes int64  `json:"allocated_bytes"`
	CachedBytes    int64  `json:"cached_bytes"`
	PeakBytes      int64  `json:"peak_bytes"`
	ActiveBuffers  int64  `json:"active_buffers"`
	CachedBuffers  int64  `json:"cached_buffers"`
	Allocations    uint64 `json:"allocations"`
	Reuses         uint64 `json:"reuses"`
	Releases       uint64 `json:"releases"`
	Rejected       uint64 `json:"rejected"`
	Closed         bool   `json:"closed"`
}

// DiagnosticsSources adalah dependensi eksplisit CollectDiagnostics. Sumber
// nil berarti seksi terkait dihilangkan dari snapshot.
type DiagnosticsSources struct {
	Scheduler     *scheduler.Scheduler
	Pool          *memory.Pool
	CorrelationID string
}

// DiagnosticsSnapshot menggabungkan snapshot lingkungan dengan statistik
// operasional eksplisit. Semua field adalah hitungan/byte/bool atau metadata
// lingkungan terdeteksi; tidak ada payload tensor, model, prompt, atau request.
type DiagnosticsSnapshot struct {
	CollectedUTC  time.Time          `json:"collected_utc"`
	CorrelationID string             `json:"correlation_id,omitempty"`
	Environment   EnvironmentInfo    `json:"environment"`
	Scheduler     *SchedulerSnapshot `json:"scheduler,omitempty"`
	Memory        *MemorySnapshot    `json:"memory,omitempty"`
}

// CollectDiagnostics mengambil snapshot lingkungan saat ini dan, bila sumber
// diberikan, statistik scheduler dan pool pada saat pemanggilan. Snapshot
// tidak memodifikasi GOMAXPROCS atau state global lain.
func CollectDiagnostics(src DiagnosticsSources) (DiagnosticsSnapshot, error) {
	if err := ValidateCorrelationID(src.CorrelationID); err != nil {
		return DiagnosticsSnapshot{}, err
	}
	snap := DiagnosticsSnapshot{
		CollectedUTC:  time.Now().UTC(),
		CorrelationID: src.CorrelationID,
		Environment:   Environment(),
	}
	if src.Scheduler != nil {
		st := src.Scheduler.Stats()
		snap.Scheduler = &SchedulerSnapshot{
			Workers:       st.Workers,
			QueueCapacity: st.QueueCapacity,
			Queued:        st.Queued,
			Running:       st.Running,
			Submitted:     st.Submitted,
			Completed:     st.Completed,
			Failed:        st.Failed,
			Panics:        st.Panics,
			Canceled:      st.Canceled,
			Closed:        st.Closed,
		}
	}
	if src.Pool != nil {
		st := src.Pool.Stats()
		snap.Memory = &MemorySnapshot{
			ActiveBytes:    st.ActiveBytes,
			AllocatedBytes: st.AllocatedBytes,
			CachedBytes:    st.CachedBytes,
			PeakBytes:      st.PeakBytes,
			ActiveBuffers:  st.ActiveBuffers,
			CachedBuffers:  st.CachedBuffers,
			Allocations:    st.Allocations,
			Reuses:         st.Reuses,
			Releases:       st.Releases,
			Rejected:       st.Rejected,
			Closed:         st.Closed,
		}
	}
	return snap, nil
}

// JSON memarshal snapshot ke JSON. Ukurannya terbatas secara konstruksi oleh
// jumlah field tetap pada tipe snapshot.
func (s DiagnosticsSnapshot) JSON() ([]byte, error) {
	data, err := json.Marshal(s)
	if err != nil {
		return nil, fmt.Errorf("marshal diagnostics snapshot: %w", err)
	}
	return data, nil
}
