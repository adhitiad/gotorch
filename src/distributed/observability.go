package distributed

import (
	"sync"
	"sync/atomic"
	"time"
)

// EventLevel adalah tingkat event observability terdistribusi.
type EventLevel string

const (
	EventLevelDebug EventLevel = "debug"
	EventLevelInfo  EventLevel = "info"
	EventLevelWarn  EventLevel = "warn"
	EventLevelError EventLevel = "error"
)

// Event adalah catatan terstruktur untuk heartbeat, transport, kolektif, dan recovery.
type Event struct {
	Time      time.Time
	Level     EventLevel
	Component string
	Name      string
	RunID     RunID
	WorkerID  WorkerID
	Rank      uint32
	Epoch     uint64
	Peer      WorkerID
	Sequence  uint64
	Err       error
	Fields    map[string]any
}

// Logger menerima event terstruktur. Implementasi harus aman untuk pemanggilan konkuren.
type Logger interface {
	LogEvent(Event)
}

// LoggerFunc mengadaptasi fungsi menjadi Logger.
type LoggerFunc func(Event)

// LogEvent mengimplementasikan Logger.
func (f LoggerFunc) LogEvent(event Event) {
	if f != nil {
		f(event)
	}
}

// NopLogger mengabaikan semua event.
type NopLogger struct{}

// LogEvent mengimplementasikan Logger.
func (NopLogger) LogEvent(Event) {}

// Metrics menyimpan counter runtime terdistribusi yang aman untuk konkurensi.
type Metrics struct {
	heartbeatTotal     atomic.Uint64
	heartbeatFailures  atomic.Uint64
	staleDetected      atomic.Uint64
	messagesSent       atomic.Uint64
	messagesReceived   atomic.Uint64
	sendFailures       atomic.Uint64
	receiveFailures    atomic.Uint64
	retries            atomic.Uint64
	duplicateMessages  atomic.Uint64
	collectivesTotal   atomic.Uint64
	collectiveFailures atomic.Uint64
	checkpointsSaved   atomic.Uint64
	checkpointFailures atomic.Uint64
	recoveries         atomic.Uint64
	reschedules        atomic.Uint64
}

// Snapshot mengembalikan salinan counter saat ini.
func (m *Metrics) Snapshot() MetricsSnapshot {
	if m == nil {
		return MetricsSnapshot{}
	}
	return MetricsSnapshot{
		HeartbeatTotal:     m.heartbeatTotal.Load(),
		HeartbeatFailures:  m.heartbeatFailures.Load(),
		StaleDetected:      m.staleDetected.Load(),
		MessagesSent:       m.messagesSent.Load(),
		MessagesReceived:   m.messagesReceived.Load(),
		SendFailures:       m.sendFailures.Load(),
		ReceiveFailures:    m.receiveFailures.Load(),
		Retries:            m.retries.Load(),
		DuplicateMessages:  m.duplicateMessages.Load(),
		CollectivesTotal:   m.collectivesTotal.Load(),
		CollectiveFailures: m.collectiveFailures.Load(),
		CheckpointsSaved:   m.checkpointsSaved.Load(),
		CheckpointFailures: m.checkpointFailures.Load(),
		Recoveries:         m.recoveries.Load(),
		Reschedules:        m.reschedules.Load(),
	}
}

// MetricsSnapshot adalah salinan counter untuk pelaporan.
type MetricsSnapshot struct {
	HeartbeatTotal     uint64 `json:"heartbeat_total"`
	HeartbeatFailures  uint64 `json:"heartbeat_failures"`
	StaleDetected      uint64 `json:"stale_detected"`
	MessagesSent       uint64 `json:"messages_sent"`
	MessagesReceived   uint64 `json:"messages_received"`
	SendFailures       uint64 `json:"send_failures"`
	ReceiveFailures    uint64 `json:"receive_failures"`
	Retries            uint64 `json:"retries"`
	DuplicateMessages  uint64 `json:"duplicate_messages"`
	CollectivesTotal   uint64 `json:"collectives_total"`
	CollectiveFailures uint64 `json:"collective_failures"`
	CheckpointsSaved   uint64 `json:"checkpoints_saved"`
	CheckpointFailures uint64 `json:"checkpoint_failures"`
	Recoveries         uint64 `json:"recoveries"`
	Reschedules        uint64 `json:"reschedules"`
}

func (m *Metrics) incHeartbeat(ok bool) {
	if m == nil {
		return
	}
	m.heartbeatTotal.Add(1)
	if !ok {
		m.heartbeatFailures.Add(1)
	}
}

func (m *Metrics) incSent(ok bool) {
	if m == nil {
		return
	}
	if ok {
		m.messagesSent.Add(1)
		return
	}
	m.sendFailures.Add(1)
}

func (m *Metrics) incReceived(ok bool) {
	if m == nil {
		return
	}
	if ok {
		m.messagesReceived.Add(1)
		return
	}
	m.receiveFailures.Add(1)
}

// HealthStatus merangkum status kesehatan worker/cluster.
type HealthStatus string

const (
	HealthStatusUnknown   HealthStatus = "unknown"
	HealthStatusHealthy   HealthStatus = "healthy"
	HealthStatusDegraded  HealthStatus = "degraded"
	HealthStatusUnhealthy HealthStatus = "unhealthy"
)

// WorkerHealth adalah status kesehatan satu worker.
type WorkerHealth struct {
	WorkerID WorkerID
	Rank     uint32
	State    MemberState
	LastSeen time.Time
	Stale    bool
}

// ClusterHealth adalah ringkasan kesehatan world.
type ClusterHealth struct {
	RunID       RunID
	Epoch       uint64
	WorldSize   uint32
	Active      int
	Failed      int
	Stale       int
	Status      HealthStatus
	Workers     []WorkerHealth
	GeneratedAt time.Time
	Metrics     MetricsSnapshot
}

// HealthMonitor menyimpan state kesehatan dan event terbaru.
type HealthMonitor struct {
	mu        sync.RWMutex
	metrics   *Metrics
	logger    Logger
	lastEvent Event
}

func NewHealthMonitor(metrics *Metrics, logger Logger) *HealthMonitor {
	if metrics == nil {
		metrics = &Metrics{}
	}
	if logger == nil {
		logger = NopLogger{}
	}
	return &HealthMonitor{metrics: metrics, logger: logger}
}

func (h *HealthMonitor) Metrics() *Metrics {
	if h == nil {
		return nil
	}
	return h.metrics
}

func (h *HealthMonitor) Log(event Event) {
	if h == nil {
		return
	}
	if event.Time.IsZero() {
		event.Time = time.Now()
	}
	h.mu.Lock()
	h.lastEvent = event
	logger := h.logger
	h.mu.Unlock()
	logger.LogEvent(event)
}

func (h *HealthMonitor) LastEvent() Event {
	if h == nil {
		return Event{}
	}
	h.mu.RLock()
	defer h.mu.RUnlock()
	return h.lastEvent
}
