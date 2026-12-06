package training

import (
	"sync"
)

// Metric menghitung dan melaporkan satu skalar metrik dari hasil batch.
type Metric interface {
	// Name mengembalikan nama metrik.
	Name() string
	// Value mengembalikan nilai agregat saat ini.
	Value() float64
	// Update memperbarui metrik dengan loss dan ukuran batch.
	Update(loss float64, batchSize int)
	// Reset mengatur ulang status agregat metrik.
	Reset()
}

// LossMetric melacak rata-rata running dari nilai loss.
type LossMetric struct {
	mu    sync.Mutex
	sum   float64
	count int64
}

// NewLossMetric membentuk LossMetric baru.
func NewLossMetric() *LossMetric {
	return &LossMetric{}
}

// Name implements Metric.
func (m *LossMetric) Name() string { return "loss" }

// Value implements Metric.
func (m *LossMetric) Value() float64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.count == 0 {
		return 0
	}
	return m.sum / float64(m.count)
}

// Update implements Metric.
func (m *LossMetric) Update(loss float64, batchSize int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.sum += loss * float64(batchSize)
	m.count += int64(batchSize)
}

// Reset implements Metric.
func (m *LossMetric) Reset() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.sum = 0
	m.count = 0
}

// MetricSet mengagregasi beberapa metrik.
type MetricSet struct {
	mu      sync.Mutex
	metrics []Metric
}

// NewMetricSet membentuk MetricSet dengan metrik yang diberikan.
func NewMetricSet(metrics ...Metric) *MetricSet {
	return &MetricSet{metrics: append([]Metric(nil), metrics...)}
}

// Add menambahkan metrik ke set.
func (s *MetricSet) Add(m Metric) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.metrics = append(s.metrics, m)
}

// Update memperbarui metrik dengan nama yang cocok.
func (s *MetricSet) Update(name string, value float64, batchSize int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, m := range s.metrics {
		if m.Name() == name {
			m.Update(value, batchSize)
			return
		}
	}
}

// Values mengembalikan peta nama metrik ke nilai saat ini.
func (s *MetricSet) Values() map[string]float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	result := make(map[string]float64, len(s.metrics))
	for _, m := range s.metrics {
		result[m.Name()] = m.Value()
	}
	return result
}

// Value mengembalikan nilai metrik dengan nama yang diberikan, atau 0 jika tidak ditemukan.
func (s *MetricSet) Value(name string) float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, m := range s.metrics {
		if m.Name() == name {
			return m.Value()
		}
	}
	return 0
}

// Reset mengatur ulang semua metrik dalam set.
func (s *MetricSet) Reset() {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, m := range s.metrics {
		m.Reset()
	}
}

// Len mengembalikan jumlah metrik dalam set.
func (s *MetricSet) Len() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.metrics)
}

// GradientNormMetric melacak norma gradien global terakhir.
type GradientNormMetric struct {
	mu    sync.Mutex
	value float64
}

// NewGradientNormMetric membentuk GradientNormMetric baru.
func NewGradientNormMetric() *GradientNormMetric {
	return &GradientNormMetric{}
}

// Name implements Metric.
func (m *GradientNormMetric) Name() string { return "grad_norm" }

// Value implements Metric.
func (m *GradientNormMetric) Value() float64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.value
}

// Update implements Metric (digunakan melalui SetValue secara langsung).
func (m *GradientNormMetric) Update(loss float64, batchSize int) {
	// Tidak ada yang dilakukan; gunakan SetValue.
}

// SetValue menetukan norma gradien.
func (m *GradientNormMetric) SetValue(v float64) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.value = v
}

// Reset implements Metric.
func (m *GradientNormMetric) Reset() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.value = 0
}
