package observability

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"sort"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// Batas registry lokal. Nilai nol pada RegistryOptions berarti default;
// batas keras menolak konfigurasi yang secara praktis tak terbatas.
const (
	DefaultMaxSeries      = 1024
	DefaultMaxDefinitions = 256
	hardMaxSeries         = 1000000
	hardMaxDefinitions    = 10000
)

// Sentinel registry metrik. Pemanggil membedakan metrik tak dikenal,
// definisi bentrok, dan penolakan batas dengan errors.Is.
var (
	ErrUnknownMetric           = errors.New("gotorch: observability unknown metric")
	ErrMetricAlreadyRegistered = errors.New("gotorch: observability metric already registered with a different definition")
	ErrTooManySeries           = errors.New("gotorch: observability metric series limit reached")
	ErrTooManyMetrics          = errors.New("gotorch: observability metric definition limit reached")
)

// RegistryOptions mengontrol batas keras registry in-process.
type RegistryOptions struct {
	// MaxSeries adalah jumlah series unik maksimum. Nol berarti
	// DefaultMaxSeries. Series baru ditolak setelah batas tercapai;
	// series yang sudah ada tetap dapat diperbarui.
	MaxSeries int
	// MaxDefinitions adalah jumlah definisi metrik maksimum. Nol
	// berarti DefaultMaxDefinitions.
	MaxDefinitions int
}

// Registry adalah koleksi metrik in-process yang aman untuk panggilan
// konkuren. Registry nol (var r Registry) dapat dipakai dan lazily
// memakai batas default; NewRegistry adalah bentuk yang dianjurkan
// karena batasnya eksplisit. Registry nil yang dipakai sebagai sink
// pencatatan berperilaku no-op sehingga kode instrumentasi tetap aman
// dipanggil tanpa registry/exporter terpasang.
type Registry struct {
	mu             sync.Mutex
	maxSeries      int
	maxDefinitions int
	definitions    map[string]*metricDefinition
	series         map[seriesKey]*metricSeries
	rejectedSeries uint64
}

// NewRegistry membuat registry kosong dengan batas tervalidasi.
func NewRegistry(opts RegistryOptions) (*Registry, error) {
	maxSeries := opts.MaxSeries
	if maxSeries == 0 {
		maxSeries = DefaultMaxSeries
	}
	maxDefinitions := opts.MaxDefinitions
	if maxDefinitions == 0 {
		maxDefinitions = DefaultMaxDefinitions
	}
	if opts.MaxSeries < 0 || opts.MaxDefinitions < 0 || maxSeries > hardMaxSeries || maxDefinitions > hardMaxDefinitions {
		return nil, fmt.Errorf("%w: metric registry limits must be positive and within hard caps", errs.ErrInvalidArgument)
	}
	return &Registry{maxSeries: maxSeries, maxDefinitions: maxDefinitions}, nil
}

// ensureInitLocked menginisialisasi Registry nilai-nol. Pemanggil wajib
// memegang mu.
func (r *Registry) ensureInitLocked() {
	if r.maxSeries <= 0 {
		r.maxSeries = DefaultMaxSeries
	}
	if r.maxDefinitions <= 0 {
		r.maxDefinitions = DefaultMaxDefinitions
	}
	if r.definitions == nil {
		r.definitions = make(map[string]*metricDefinition)
	}
	if r.series == nil {
		r.series = make(map[seriesKey]*metricSeries)
	}
}

type metricDefinition struct {
	public    MetricDefinition
	labelSets map[string]map[string]struct{}
}

type seriesKey struct {
	metric string
	labels string
}

type metricSeries struct {
	name         string
	kind         MetricKind
	labels       map[string]string
	keyLabels    string
	value        float64
	count        uint64
	sum          float64
	bucketCounts []uint64
}

// Register mendaftarkan definisi baru. Mendaftarkan ulang definisi yang
// identik adalah no-op sukses; nama yang sama dengan definisi berbeda
// ditolak agar arti metrik tidak berubah di tengah proses.
func (r *Registry) Register(def MetricDefinition) error {
	if r == nil {
		return fmt.Errorf("%w: nil metric registry", errs.ErrInvalidArgument)
	}
	if err := def.Validate(); err != nil {
		return err
	}
	canonical := canonicalDefinition(def)
	r.mu.Lock()
	defer r.mu.Unlock()
	r.ensureInitLocked()
	if existing, ok := r.definitions[canonical.Name]; ok {
		if reflect.DeepEqual(existing.public, canonical) {
			return nil
		}
		return fmt.Errorf("%w: %w: metric name already registered", ErrMetricAlreadyRegistered, errs.ErrInvalidArgument)
	}
	if len(r.definitions) >= r.maxDefinitions {
		return fmt.Errorf("%w: %w: metric definition limit reached", ErrTooManyMetrics, errs.ErrResourceExhausted)
	}
	stored := &metricDefinition{public: canonical, labelSets: make(map[string]map[string]struct{}, len(canonical.Labels))}
	for _, label := range canonical.Labels {
		set := make(map[string]struct{}, len(label.Values))
		for _, value := range label.Values {
			set[value] = struct{}{}
		}
		stored.labelSets[label.Name] = set
	}
	r.definitions[canonical.Name] = stored
	return nil
}

func canonicalDefinition(def MetricDefinition) MetricDefinition {
	out := MetricDefinition{
		Name:        def.Name,
		Kind:        def.Kind,
		Description: def.Description,
		Unit:        def.Unit,
	}
	if len(def.Labels) > 0 {
		out.Labels = make([]LabelSpec, len(def.Labels))
		for i, label := range def.Labels {
			values := append([]string(nil), label.Values...)
			sort.Strings(values)
			out.Labels[i] = LabelSpec{Name: label.Name, Values: values}
		}
		sort.Slice(out.Labels, func(i, j int) bool { return out.Labels[i].Name < out.Labels[j].Name })
	}
	if len(def.Buckets) > 0 {
		out.Buckets = append([]float64(nil), def.Buckets...)
	}
	return out
}

// RegisterDefaults mendaftarkan seluruh katalog DefaultDefinitions.
// Panggilan berulang aman selama definisi tidak berubah.
func (r *Registry) RegisterDefaults() error {
	if r == nil {
		return fmt.Errorf("%w: nil metric registry", errs.ErrInvalidArgument)
	}
	for _, def := range DefaultDefinitions() {
		if err := r.Register(def); err != nil {
			return err
		}
	}
	return nil
}

// Definitions mengembalikan salinan definisi terdaftar terurut nama.
func (r *Registry) Definitions() []MetricDefinition {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.ensureInitLocked()
	out := make([]MetricDefinition, 0, len(r.definitions))
	for _, stored := range r.definitions {
		out = append(out, canonicalDefinition(stored.public))
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

// Inc menaikkan counter atau gauge bernama satu. Pada registry nil
// panggilan ini no-op.
func (r *Registry) Inc(name string, labels map[string]string) error {
	return r.Add(name, labels, 1)
}

// Add menambahkan delta ke counter (delta wajib >= 0) atau gauge
// (delta finite, boleh negatif). Histogram ditolak di sini; gunakan
// Observe. Pada registry nil panggilan ini no-op.
func (r *Registry) Add(name string, labels map[string]string, delta float64) error {
	if r == nil {
		return nil
	}
	if math.IsNaN(delta) || math.IsInf(delta, 0) {
		return fmt.Errorf("%w: metric delta must be finite", errs.ErrInvalidArgument)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.ensureInitLocked()
	// Delta negatif pada counter ditolak sebelum series apa pun dibuat:
	// seriesForLocked membuat series baru yang akan tetap terdaftar
	// (dan mengonsumsi kardinalitas) walau panggilan ini kemudian gagal.
	if def, ok := r.definitions[name]; ok && def.public.Kind == MetricKindCounter && delta < 0 {
		return fmt.Errorf("%w: counter delta must not be negative", errs.ErrInvalidArgument)
	}
	def, series, err := r.seriesForLocked(name, labels, func(kind MetricKind) bool {
		return kind == MetricKindCounter || kind == MetricKindGauge
	})
	if err != nil {
		return err
	}
	switch def.public.Kind {
	case MetricKindCounter:
		if delta < 0 {
			return fmt.Errorf("%w: counter delta must not be negative", errs.ErrInvalidArgument)
		}
		next := series.value + delta
		if math.IsInf(next, 0) || math.IsNaN(next) {
			return fmt.Errorf("%w: counter value would overflow", errs.ErrInvalidArgument)
		}
		series.value = next
	case MetricKindGauge:
		next := series.value + delta
		if math.IsInf(next, 0) || math.IsNaN(next) {
			return fmt.Errorf("%w: gauge value would overflow", errs.ErrInvalidArgument)
		}
		series.value = next
	default:
		return fmt.Errorf("%w: metric kind does not accept additive updates", errs.ErrInvalidArgument)
	}
	return nil
}

// SetGauge menetapkan nilai gauge secara absolut. Pada registry nil
// panggilan ini no-op.
func (r *Registry) SetGauge(name string, labels map[string]string, value float64) error {
	if r == nil {
		return nil
	}
	if math.IsNaN(value) || math.IsInf(value, 0) {
		return fmt.Errorf("%w: gauge value must be finite", errs.ErrInvalidArgument)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.ensureInitLocked()
	def, series, err := r.seriesForLocked(name, labels, func(kind MetricKind) bool {
		return kind == MetricKindGauge
	})
	if err != nil {
		return err
	}
	if def.public.Kind != MetricKindGauge {
		return fmt.Errorf("%w: metric kind is not a gauge", errs.ErrInvalidArgument)
	}
	series.value = value
	return nil
}

// Observe mencatat satu sampel ke histogram: count, sum, dan bucket
// kumulatif implisit bertambah. Nilai wajib finite dan non-negatif.
// Pada registry nil panggilan ini no-op.
func (r *Registry) Observe(name string, labels map[string]string, value float64) error {
	if r == nil {
		return nil
	}
	if math.IsNaN(value) || math.IsInf(value, 0) || value < 0 {
		return fmt.Errorf("%w: histogram observation must be finite and non-negative", errs.ErrInvalidArgument)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.ensureInitLocked()
	def, series, err := r.seriesForLocked(name, labels, func(kind MetricKind) bool {
		return kind == MetricKindHistogram
	})
	if err != nil {
		return err
	}
	if def.public.Kind != MetricKindHistogram {
		return fmt.Errorf("%w: metric kind is not a histogram", errs.ErrInvalidArgument)
	}
	nextSum := series.sum + value
	if math.IsInf(nextSum, 0) || math.IsNaN(nextSum) {
		return fmt.Errorf("%w: histogram sum would overflow", errs.ErrInvalidArgument)
	}
	idx := sort.SearchFloat64s(def.public.Buckets, value)
	series.bucketCounts[idx]++
	series.count++
	series.sum = nextSum
	return nil
}

// seriesForLocked memvalidasi label terhadap skema jenis dan mengembalikan
// series yang ada atau membuat yang baru dalam batas kardinalitas.
// Pemanggil wajib memegang mu dan sudah menginisialisasi registry.
func (r *Registry) seriesForLocked(name string, labels map[string]string, kindOK func(MetricKind) bool) (*metricDefinition, *metricSeries, error) {
	def, ok := r.definitions[name]
	if !ok {
		return nil, nil, fmt.Errorf("%w: %w: unknown metric", ErrUnknownMetric, errs.ErrInvalidArgument)
	}
	if kindOK != nil && !kindOK(def.public.Kind) {
		// Jenis tidak cocok ditolak sebelum series apa pun dibuat,
		// agar panggilan salah-jenis tidak mengonsumsi kardinalitas.
		return nil, nil, fmt.Errorf("%w: metric kind mismatch", errs.ErrInvalidArgument)
	}
	// Skema wajib persis: semua label terdaftar ada, tidak ada label lain,
	// dan setiap nilai termasuk himpunan tertutup definisi.
	if len(labels) != len(def.public.Labels) {
		return nil, nil, fmt.Errorf("%w: metric label set does not match the registered schema", errs.ErrInvalidArgument)
	}
	var encoded strings.Builder
	for _, spec := range def.public.Labels {
		value, present := labels[spec.Name]
		if !present {
			return nil, nil, fmt.Errorf("%w: metric label set does not match the registered schema", errs.ErrInvalidArgument)
		}
		if _, allowed := def.labelSets[spec.Name][value]; !allowed {
			return nil, nil, fmt.Errorf("%w: metric label value is outside the registered closed set", errs.ErrInvalidArgument)
		}
		encoded.WriteString(spec.Name)
		encoded.WriteByte('=')
		encoded.WriteString(value)
		encoded.WriteByte(0x1f)
	}
	key := seriesKey{metric: def.public.Name, labels: encoded.String()}
	if existing, ok := r.series[key]; ok {
		return def, existing, nil
	}
	if len(r.series) >= r.maxSeries {
		r.rejectedSeries++
		return nil, nil, fmt.Errorf("%w: %w: metric series limit reached", ErrTooManySeries, errs.ErrResourceExhausted)
	}
	copied := make(map[string]string, len(labels))
	for _, spec := range def.public.Labels {
		copied[spec.Name] = labels[spec.Name]
	}
	created := &metricSeries{name: def.public.Name, kind: def.public.Kind, labels: copied, keyLabels: key.labels}
	if def.public.Kind == MetricKindHistogram {
		created.bucketCounts = make([]uint64, len(def.public.Buckets)+1)
	}
	r.series[key] = created
	return def, created, nil
}
