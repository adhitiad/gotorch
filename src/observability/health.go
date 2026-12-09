package observability

import (
	"fmt"
	"runtime"
	"sort"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/storage"
)

// MaxHealthQueues adalah batas jumlah antrean dalam satu health snapshot.
const MaxHealthQueues = 32

// Liveness adalah sumbu hidup proses: handler yang menjawab berarti
// proses hidup, terlepas dari kesiapan model/worker.
type Liveness string

const (
	LivenessUnknown Liveness = "unknown"
	LivenessAlive   Liveness = "alive"
	LivenessDead    Liveness = "dead"
)

func (l Liveness) Valid() bool {
	switch l {
	case LivenessUnknown, LivenessAlive, LivenessDead:
		return true
	default:
		return false
	}
}

func (l Liveness) String() string {
	if l.Valid() {
		return string(l)
	}
	return "unknown"
}

// Readiness adalah sumbu kesiapan menerima pekerjaan baru.
type Readiness string

const (
	ReadinessUnknown  Readiness = "unknown"
	ReadinessReady    Readiness = "ready"
	ReadinessNotReady Readiness = "not_ready"
)

func (r Readiness) Valid() bool {
	switch r {
	case ReadinessUnknown, ReadinessReady, ReadinessNotReady:
		return true
	default:
		return false
	}
}

func (r Readiness) String() string {
	if r.Valid() {
		return string(r)
	}
	return "unknown"
}

// HealthState adalah ringkasan turunan yang membedakan healthy,
// degraded (melayani tetapi terganggu), draining (menolak pekerjaan
// baru untuk menyelesaikan yang berjalan), not_ready, dan dead.
type HealthState string

const (
	HealthStateUnknown  HealthState = "unknown"
	HealthStateHealthy  HealthState = "healthy"
	HealthStateDegraded HealthState = "degraded"
	HealthStateDraining HealthState = "draining"
	HealthStateNotReady HealthState = "not_ready"
	HealthStateDead     HealthState = "dead"
)

func (s HealthState) Valid() bool {
	switch s {
	case HealthStateUnknown, HealthStateHealthy, HealthStateDegraded,
		HealthStateDraining, HealthStateNotReady, HealthStateDead:
		return true
	default:
		return false
	}
}

func (s HealthState) String() string {
	if s.Valid() {
		return string(s)
	}
	return "unknown"
}

// HealthReason adalah kode sebab stabil untuk state saat ini.
type HealthReason string

const (
	HealthReasonOK                HealthReason = "ok"
	HealthReasonUnknown           HealthReason = "unknown"
	HealthReasonProcessDead       HealthReason = "process_dead"
	HealthReasonShuttingDown      HealthReason = "shutting_down"
	HealthReasonNoModels          HealthReason = "no_models"
	HealthReasonWorkerUnavailable HealthReason = "worker_unavailable"
	HealthReasonQueueSaturated    HealthReason = "queue_saturated"
	HealthReasonMemoryPressure    HealthReason = "memory_pressure"
	HealthReasonDegraded          HealthReason = "degraded"
)

func (r HealthReason) Valid() bool {
	switch r {
	case HealthReasonOK, HealthReasonUnknown, HealthReasonProcessDead,
		HealthReasonShuttingDown, HealthReasonNoModels,
		HealthReasonWorkerUnavailable, HealthReasonQueueSaturated,
		HealthReasonMemoryPressure, HealthReasonDegraded:
		return true
	default:
		return false
	}
}

func (r HealthReason) String() string {
	if r.Valid() {
		return string(r)
	}
	return "unknown"
}

// WorkerCounts adalah rekap jumlah registrasi worker per state. Expired
// dihitung terpisah dari state terakhirnya, sehingga kelima hitungan
// menjumlah ke Total.
type WorkerCounts struct {
	Total    int `json:"total"`
	Ready    int `json:"ready"`
	Loading  int `json:"loading"`
	Draining int `json:"draining"`
	Unloaded int `json:"unloaded"`
	Expired  int `json:"expired"`
}

// QueueSnapshot adalah satu antrean terbaca: nama token terbatas,
// kedalaman saat ini, dan kapasitas (0 berarti tak diketahui pemilik).
type QueueSnapshot struct {
	Name     string `json:"name"`
	Depth    int64  `json:"depth"`
	Capacity int64  `json:"capacity"`
}

func (q QueueSnapshot) saturated() bool {
	return q.Capacity > 0 && q.Depth >= q.Capacity
}

// MappingSnapshot adalah hitungan mapping OS dari statistik storage
// proses: jumlah mapping terbuka, byte termedap, dan handle tertunda.
// Mapped bytes adalah byte virtual yang dipetakan, bukan RSS.
type MappingSnapshot struct {
	OpenMappings       int64 `json:"open_mappings"`
	MappedBytes        int64 `json:"mapped_bytes"`
	OutstandingHandles int64 `json:"outstanding_handles"`
}

// CollectMappings mengambil statistik mapping proses saat ini.
func CollectMappings() MappingSnapshot {
	st := storage.Stats()
	return MappingSnapshot{
		OpenMappings:       st.OpenMappings,
		MappedBytes:        st.MappedBytes,
		OutstandingHandles: st.OutstandingHandles,
	}
}

// FDInfo adalah hasil hitung file descriptor proses bila platform
// menyediakannya (Linux /proc/self/fd); platform lain melaporkan
// Available=false secara eksplisit daripada menebak angka.
type FDInfo struct {
	Available bool  `json:"available"`
	Count     int64 `json:"count"`
}

// HealthSnapshot adalah snapshot kesehatan berbatas: seluruh bidang
// adalah hitungan, status, dan kode sebab — tidak ada identitas worker
// per item, path, atau payload.
type HealthSnapshot struct {
	CollectedAt     time.Time       `json:"collected_at"`
	Liveness        Liveness        `json:"liveness"`
	Readiness       Readiness       `json:"readiness"`
	State           HealthState     `json:"state"`
	Reason          HealthReason    `json:"reason"`
	Degraded        bool            `json:"degraded"`
	Draining        bool            `json:"draining"`
	Workers         WorkerCounts    `json:"workers"`
	Queues          []QueueSnapshot `json:"queues,omitempty"`
	TruncatedQueues int             `json:"truncated_queues,omitempty"`
	Sessions        int64           `json:"sessions"`
	Goroutines      int             `json:"goroutines"`
	FileDescriptors FDInfo          `json:"file_descriptors"`
	Mappings        MappingSnapshot `json:"mappings"`
	CacheBytes      int64           `json:"cache_bytes"`
	CacheCapacity   int64           `json:"cache_capacity_bytes"`
}

func expectedState(liveness Liveness, readiness Readiness, degraded, draining bool) HealthState {
	switch {
	case liveness == LivenessDead:
		return HealthStateDead
	case liveness == LivenessUnknown:
		return HealthStateUnknown
	case draining:
		return HealthStateDraining
	case readiness != ReadinessReady:
		return HealthStateNotReady
	case degraded:
		return HealthStateDegraded
	default:
		return HealthStateHealthy
	}
}

// Ready melaporkan kesiapan menerima pekerjaan baru.
func (s HealthSnapshot) Ready() bool { return s.Readiness == ReadinessReady }

// PublicHealth adalah proyeksi minimal untuk pemanggil tak terautentikasi:
// hanya status ringkas dan kesiapan, tanpa hitungan/alasan/internal.
type PublicHealth struct {
	Status string `json:"status"`
	Ready  bool   `json:"ready"`
}

// Public memproyeksikan snapshot ke bentuk publik minimal. Status
// healthy dipetakan ke "ok" agar probe liveness lama tetap kompatibel.
func (s HealthSnapshot) Public() PublicHealth {
	switch s.State {
	case HealthStateHealthy:
		return PublicHealth{Status: "ok", Ready: true}
	case HealthStateDegraded:
		return PublicHealth{Status: "degraded", Ready: true}
	case HealthStateDraining:
		return PublicHealth{Status: "draining"}
	case HealthStateDead:
		return PublicHealth{Status: "dead"}
	case HealthStateNotReady:
		return PublicHealth{Status: "not_ready"}
	default:
		return PublicHealth{Status: "unknown"}
	}
}

// Validate memeriksa snapshot konsisten: enum dikenal, State adalah
// turunan yang benar dari sumbu-sumbunya, hitungan non-negatif, nama
// antrean token unik, dan jumlah antrean dalam batas.
func (s HealthSnapshot) Validate() error {
	if s.CollectedAt.IsZero() {
		return fmt.Errorf("%w: health snapshot time is required", errs.ErrInvalidArgument)
	}
	if !s.Liveness.Valid() || !s.Readiness.Valid() || !s.State.Valid() || !s.Reason.Valid() {
		return fmt.Errorf("%w: health snapshot has an unknown state component", errs.ErrInvalidArgument)
	}
	if want := expectedState(s.Liveness, s.Readiness, s.Degraded, s.Draining); s.State != want {
		return fmt.Errorf("%w: health snapshot state is inconsistent with liveness/readiness", errs.ErrInvalidArgument)
	}
	if s.Draining && s.Readiness == ReadinessReady {
		return fmt.Errorf("%w: draining snapshot must not report ready", errs.ErrInvalidArgument)
	}
	w := s.Workers
	if w.Total < 0 || w.Ready < 0 || w.Loading < 0 || w.Draining < 0 || w.Unloaded < 0 || w.Expired < 0 {
		return fmt.Errorf("%w: worker counts must not be negative", errs.ErrInvalidArgument)
	}
	if w.Ready > w.Total || w.Loading > w.Total || w.Draining > w.Total || w.Unloaded > w.Total || w.Expired > w.Total {
		return fmt.Errorf("%w: worker state count exceeds total", errs.ErrInvalidArgument)
	}
	if len(s.Queues) > MaxHealthQueues {
		return fmt.Errorf("%w: health snapshot exceeds the queue bound", errs.ErrInvalidArgument)
	}
	seen := make(map[string]struct{}, len(s.Queues))
	for _, q := range s.Queues {
		if !validComponent(q.Name) {
			return fmt.Errorf("%w: health queue name is not a bounded token", errs.ErrInvalidArgument)
		}
		if q.Depth < 0 || q.Capacity < 0 {
			return fmt.Errorf("%w: health queue counts must not be negative", errs.ErrInvalidArgument)
		}
		if _, dup := seen[q.Name]; dup {
			return fmt.Errorf("%w: duplicate health queue name", errs.ErrInvalidArgument)
		}
		seen[q.Name] = struct{}{}
	}
	if s.TruncatedQueues < 0 || s.Sessions < 0 || s.Goroutines < 0 ||
		s.CacheBytes < 0 || s.CacheCapacity < 0 ||
		s.Mappings.OpenMappings < 0 || s.Mappings.MappedBytes < 0 || s.Mappings.OutstandingHandles < 0 {
		return fmt.Errorf("%w: health snapshot counts must not be negative", errs.ErrInvalidArgument)
	}
	if !s.FileDescriptors.Available && s.FileDescriptors.Count != 0 {
		return fmt.Errorf("%w: unavailable file descriptor count must be zero", errs.ErrInvalidArgument)
	}
	if s.FileDescriptors.Count < 0 {
		return fmt.Errorf("%w: file descriptor count must not be negative", errs.ErrInvalidArgument)
	}
	return nil
}

// HealthInputs adalah masukan eksplisit pemilik subsistem untuk
// CollectHealth. Field nol berarti tidak dinyatakan oleh pemilik;
// kolektor mengisi goroutine/FD/mapping proses saat ini.
type HealthInputs struct {
	Liveness        Liveness
	Ready           bool
	Draining        bool
	Degraded        bool
	Reason          HealthReason
	Workers         WorkerCounts
	Queues          []QueueSnapshot
	Sessions        int64
	Goroutines      int
	FileDescriptors *FDInfo
	Mappings        *MappingSnapshot
	CacheBytes      int64
	CacheCapacity   int64
	MemoryPressure  bool
	CollectedAt     time.Time
}

// CollectHealth membangun snapshot konsisten dari masukan pemilik dengan
// penurunan state/ reason terdokumentasi di Validate dan kode ini.
// Antrean disalin, diurutkan nama, dan dipotong ke MaxHealthQueues.
func CollectHealth(in HealthInputs) (HealthSnapshot, error) {
	liveness := in.Liveness
	if liveness == "" {
		liveness = LivenessAlive
	}
	if !liveness.Valid() {
		return HealthSnapshot{}, fmt.Errorf("%w: unknown liveness", errs.ErrInvalidArgument)
	}
	if in.Reason != "" && !in.Reason.Valid() {
		return HealthSnapshot{}, fmt.Errorf("%w: unknown health reason", errs.ErrInvalidArgument)
	}
	w := in.Workers
	if w.Total < 0 || w.Ready < 0 || w.Loading < 0 || w.Draining < 0 || w.Unloaded < 0 || w.Expired < 0 {
		return HealthSnapshot{}, fmt.Errorf("%w: worker counts must not be negative", errs.ErrInvalidArgument)
	}
	if in.Sessions < 0 || in.CacheBytes < 0 || in.CacheCapacity < 0 {
		return HealthSnapshot{}, fmt.Errorf("%w: health counts must not be negative", errs.ErrInvalidArgument)
	}
	queues := append([]QueueSnapshot(nil), in.Queues...)
	sort.Slice(queues, func(i, j int) bool { return queues[i].Name < queues[j].Name })
	for i, q := range queues {
		if !validComponent(q.Name) || q.Depth < 0 || q.Capacity < 0 {
			return HealthSnapshot{}, fmt.Errorf("%w: invalid health queue snapshot at sorted position %d", errs.ErrInvalidArgument, i)
		}
		if i > 0 && queues[i-1].Name == q.Name {
			return HealthSnapshot{}, fmt.Errorf("%w: duplicate health queue name", errs.ErrInvalidArgument)
		}
	}
	truncated := 0
	if len(queues) > MaxHealthQueues {
		truncated = len(queues) - MaxHealthQueues
		queues = queues[:MaxHealthQueues]
	}
	saturated := false
	for _, q := range queues {
		if q.saturated() {
			saturated = true
			break
		}
	}
	workersDegraded := w.Total > 0 && w.Ready < w.Total
	degraded := in.Degraded || in.MemoryPressure || saturated || workersDegraded

	readiness := ReadinessNotReady
	if liveness != LivenessDead && !in.Draining && in.Ready {
		readiness = ReadinessReady
	}
	reason := deriveReason(liveness, in, readiness, degraded, saturated, workersDegraded)
	if in.Reason != "" && liveness != LivenessDead && !in.Draining {
		reason = in.Reason
	}
	goroutines := in.Goroutines
	if goroutines <= 0 {
		goroutines = runtime.NumGoroutine()
	}
	fd := FDInfo{}
	if in.FileDescriptors != nil {
		fd = *in.FileDescriptors
		if !fd.Available {
			fd.Count = 0
		}
	} else {
		fd = CollectFileDescriptors()
	}
	mappings := CollectMappings()
	if in.Mappings != nil {
		mappings = *in.Mappings
	}
	collected := in.CollectedAt
	if collected.IsZero() {
		collected = time.Now().UTC()
	}
	snap := HealthSnapshot{
		CollectedAt:     collected,
		Liveness:        liveness,
		Readiness:       readiness,
		Reason:          reason,
		Degraded:        degraded,
		Draining:        in.Draining,
		Workers:         w,
		Queues:          queues,
		TruncatedQueues: truncated,
		Sessions:        in.Sessions,
		Goroutines:      goroutines,
		FileDescriptors: fd,
		Mappings:        mappings,
		CacheBytes:      in.CacheBytes,
		CacheCapacity:   in.CacheCapacity,
	}
	snap.State = expectedState(snap.Liveness, snap.Readiness, snap.Degraded, snap.Draining)
	if err := snap.Validate(); err != nil {
		return HealthSnapshot{}, err
	}
	return snap, nil
}

func deriveReason(liveness Liveness, in HealthInputs, readiness Readiness, degraded, saturated, workersDegraded bool) HealthReason {
	switch {
	case liveness == LivenessDead:
		return HealthReasonProcessDead
	case in.Draining:
		return HealthReasonShuttingDown
	case readiness != ReadinessReady:
		if in.Workers.Total > 0 && in.Workers.Ready == 0 {
			return HealthReasonWorkerUnavailable
		}
		return HealthReasonNoModels
	case saturated:
		return HealthReasonQueueSaturated
	case in.MemoryPressure:
		return HealthReasonMemoryPressure
	case workersDegraded:
		return HealthReasonWorkerUnavailable
	case degraded:
		return HealthReasonDegraded
	default:
		return HealthReasonOK
	}
}
