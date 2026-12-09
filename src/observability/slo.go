package observability

import (
	"fmt"
	"math"
	"slices"

	"github.com/adhitiad/gotorch/src/errs"
)

// SLOKind adalah jenis indikator tingkat layanan yang dapat dievaluasi
// dari snapshot metrik/health/memori yang sudah ada.
type SLOKind string

const (
	SLOKindErrorRate          SLOKind = "error_rate"
	SLOKindLatencyAvg         SLOKind = "latency_avg"
	SLOKindLatencyP95Bucket   SLOKind = "latency_p95_bucket"
	SLOKindQueueSaturation    SLOKind = "queue_saturation"
	SLOKindWorkerAvailability SLOKind = "worker_availability"
	SLOKindMemoryBudget       SLOKind = "memory_budget"
)

func (k SLOKind) Valid() bool {
	switch k {
	case SLOKindErrorRate, SLOKindLatencyAvg, SLOKindLatencyP95Bucket,
		SLOKindQueueSaturation, SLOKindWorkerAvailability, SLOKindMemoryBudget:
		return true
	}
	return false
}

func (k SLOKind) String() string {
	if k.Valid() {
		return string(k)
	}
	return "unknown"
}

// lowerIsBetter melaporkan arah objektif: jenis ini terpenuhi bila nilai
// indikator <= objektif. Worker availability adalah satu-satunya jenis
// higher-is-better.
func (k SLOKind) lowerIsBetter() bool {
	return k != SLOKindWorkerAvailability
}

// SLOState adalah hasil evaluasi satu SLO.
type SLOState string

const (
	SLOStateMet              SLOState = "met"
	SLOStateBreached         SLOState = "breached"
	SLOStateInsufficientData SLOState = "insufficient_data"
)

func (s SLOState) Valid() bool {
	switch s {
	case SLOStateMet, SLOStateBreached, SLOStateInsufficientData:
		return true
	}
	return false
}

func (s SLOState) String() string {
	if s.Valid() {
		return string(s)
	}
	return "unknown"
}

// SLODefinition adalah satu objektif layanan: seri metrik (atau sumber
// health/memori), jenis indikator, dan nilai objektif. Labels adalah
// selektor subset persis pada label series; label outcome tidak boleh
// menjadi selektor error_rate karena success/error dipasangkan oleh
// evaluator. WindowSeconds mendokumentasikan jendela ambisi
// deployment (misalnya untuk recording rule exporter); evaluator lokal
// mengevaluasi snapshot kumulatif yang diberikan apa adanya.
type SLODefinition struct {
	Name          string            `json:"name"`
	Kind          SLOKind           `json:"kind"`
	Description   string            `json:"description"`
	MetricName    string            `json:"metric_name,omitempty"`
	Labels        map[string]string `json:"labels,omitempty"`
	Component     string            `json:"component,omitempty"`
	Objective     float64           `json:"objective"`
	BudgetBytes   int64             `json:"budget_bytes,omitempty"`
	WindowSeconds int               `json:"window_seconds,omitempty"`
}

// Validate memeriksa definisi aman dipakai: nama token, jenis dikenal,
// metrik berprefix gotorch_ untuk jenis metrik, selektor label token
// terbatas, objektif pada rentang yang masuk akal per jenis, dan budget
// hanya untuk memory_budget.
func (d SLODefinition) Validate() error {
	if !validComponent(d.Name) {
		return fmt.Errorf("%w: SLO name must be a bounded token", errs.ErrInvalidArgument)
	}
	if !d.Kind.Valid() {
		return fmt.Errorf("%w: unknown SLO kind", errs.ErrInvalidArgument)
	}
	if len(d.Description) == 0 || len(d.Description) > MaxMetricDescription || hasControl(d.Description) {
		return fmt.Errorf("%w: SLO description is missing, oversized, or contains control characters", errs.ErrInvalidArgument)
	}
	if math.IsNaN(d.Objective) || math.IsInf(d.Objective, 0) {
		return fmt.Errorf("%w: SLO objective must be finite", errs.ErrInvalidArgument)
	}
	switch d.Kind {
	case SLOKindErrorRate, SLOKindQueueSaturation, SLOKindWorkerAvailability:
		if d.Objective < 0 || d.Objective > 1 {
			return fmt.Errorf("%w: ratio SLO objective must be between 0 and 1", errs.ErrInvalidArgument)
		}
	case SLOKindMemoryBudget:
		if d.Objective <= 0 || d.Objective > 1 {
			return fmt.Errorf("%w: memory budget objective must be a ratio in (0,1]", errs.ErrInvalidArgument)
		}
		if d.BudgetBytes <= 0 {
			return fmt.Errorf("%w: memory SLO requires a positive byte budget", errs.ErrInvalidArgument)
		}
		if !validMemoryComponentName(d.Component) {
			return fmt.Errorf("%w: memory SLO requires a known component", errs.ErrInvalidArgument)
		}
	default: // latency kinds
		if d.Objective <= 0 {
			return fmt.Errorf("%w: latency SLO objective must be positive", errs.ErrInvalidArgument)
		}
	}
	if d.Kind == SLOKindMemoryBudget {
		if d.MetricName != "" {
			return fmt.Errorf("%w: memory SLO must not declare a metric name", errs.ErrInvalidArgument)
		}
	} else if d.Kind == SLOKindQueueSaturation || d.Kind == SLOKindWorkerAvailability {
		if d.MetricName != "" || d.Component != "" {
			return fmt.Errorf("%w: health SLO must not declare a metric or component", errs.ErrInvalidArgument)
		}
	} else {
		if !validMetricName(d.MetricName) {
			return fmt.Errorf("%w: metric SLO requires a valid gotorch_ metric name", errs.ErrInvalidArgument)
		}
		if d.Component != "" || d.BudgetBytes != 0 {
			return fmt.Errorf("%w: metric SLO must not declare a component or budget", errs.ErrInvalidArgument)
		}
	}
	if d.BudgetBytes < 0 {
		return fmt.Errorf("%w: SLO byte budget must not be negative", errs.ErrInvalidArgument)
	}
	if d.WindowSeconds < 0 {
		return fmt.Errorf("%w: SLO window must not be negative", errs.ErrInvalidArgument)
	}
	if len(d.Labels) > MaxLabelsPerMetric {
		return fmt.Errorf("%w: SLO label selector declares too many labels", errs.ErrInvalidArgument)
	}
	for name, value := range d.Labels {
		if !validToken(name, MaxLabelNameLength, true) || isReservedLabelName(name) {
			return fmt.Errorf("%w: SLO label selector name is invalid or reserved", errs.ErrInvalidArgument)
		}
		if !validToken(value, MaxLabelValueLength, false) {
			return fmt.Errorf("%w: SLO label selector value must be a bounded token", errs.ErrInvalidArgument)
		}
		if d.Kind == SLOKindErrorRate && name == "outcome" {
			return fmt.Errorf("%w: error-rate SLO must not select a single outcome", errs.ErrInvalidArgument)
		}
	}
	return nil
}

// SLOInputs adalah snapshot masukan evaluasi. Salah satu sumber boleh
// nil; SLO yang sumbernya tidak ada berstatus insufficient_data.
type SLOInputs struct {
	Metrics Snapshot        `json:"-"`
	Health  *HealthSnapshot `json:"-"`
	Memory  *MemoryProfile  `json:"-"`
}

// SLOEvaluation adalah hasil satu SLO: nilai indikator terukur (nil bila
// data kurang), objektif, dan state. Unit adalah "ratio" untuk jenis
// rasio, "seconds" untuk latensi bila seri menyatakannya, atau "bytes"
// tidak dipakai (memory_budget dievaluasi sebagai rasio terhadap
// budget).
type SLOEvaluation struct {
	Name      string   `json:"name"`
	Kind      SLOKind  `json:"kind"`
	State     SLOState `json:"state"`
	Value     *float64 `json:"value,omitempty"`
	Objective float64  `json:"objective"`
	Unit      string   `json:"unit"`
	// ExceedsScale menandai p95 yang berada di bucket overflow +Inf:
	// state sudah breached dan Value sengaja kosong karena nilai
	// terhingga tidak ada pada resolusi bucket ini.
	ExceedsScale bool `json:"exceeds_scale,omitempty"`
}

// EvaluateSLO mengevaluasi satu definisi terhadap snapshot masukan.
func EvaluateSLO(def SLODefinition, in SLOInputs) SLOEvaluation {
	ev := SLOEvaluation{Name: def.Name, Kind: def.Kind, Objective: def.Objective, State: SLOStateInsufficientData}
	setValue := func(v float64, unit string) SLOEvaluation {
		ev.Value = &v
		ev.Unit = unit
		met := v <= def.Objective
		if !def.Kind.lowerIsBetter() {
			met = v >= def.Objective
		}
		if met {
			ev.State = SLOStateMet
		} else {
			ev.State = SLOStateBreached
		}
		return ev
	}
	switch def.Kind {
	case SLOKindErrorRate:
		var successes, failures float64
		for _, series := range matchingSeries(def, in.Metrics) {
			switch series.Labels["outcome"] {
			case "success":
				successes += series.Value
			case "error":
				failures += series.Value
			}
		}
		if successes+failures <= 0 {
			return ev
		}
		return setValue(failures/(successes+failures), "ratio")
	case SLOKindLatencyAvg:
		series, ok := singleHistogram(def, in.Metrics)
		if !ok || series.Count == 0 {
			return ev
		}
		unit := series.Unit
		if unit == "" {
			unit = "seconds"
		}
		return setValue(series.Sum/float64(series.Count), unit)
	case SLOKindLatencyP95Bucket:
		series, ok := singleHistogram(def, in.Metrics)
		if !ok || series.Count == 0 {
			return ev
		}
		v, found := bucketP95(series)
		if !found {
			return ev
		}
		unit := series.Unit
		if unit == "" {
			unit = "seconds"
		}
		if math.IsInf(v, 1) {
			ev.State = SLOStateBreached
			ev.Unit = unit
			ev.ExceedsScale = true
			return ev
		}
		return setValue(v, unit)
	case SLOKindQueueSaturation:
		if in.Health == nil {
			return ev
		}
		var maxRatio float64
		found := false
		for _, q := range in.Health.Queues {
			if q.Capacity <= 0 {
				continue
			}
			ratio := float64(q.Depth) / float64(q.Capacity)
			if !found || ratio > maxRatio {
				maxRatio = ratio
				found = true
			}
		}
		if !found {
			return ev
		}
		return setValue(maxRatio, "ratio")
	case SLOKindWorkerAvailability:
		if in.Health == nil || in.Health.Workers.Total <= 0 {
			return ev
		}
		return setValue(float64(in.Health.Workers.Ready)/float64(in.Health.Workers.Total), "ratio")
	case SLOKindMemoryBudget:
		if in.Memory == nil {
			return ev
		}
		comp, ok := in.Memory.Component(def.Component)
		if !ok || comp.Provenance == MemoryUnavailable {
			return ev
		}
		return setValue(float64(comp.Bytes)/float64(def.BudgetBytes), "ratio")
	default:
		return ev
	}
}

func matchingSeries(def SLODefinition, snap Snapshot) []MetricSnapshot {
	var out []MetricSnapshot
	for _, series := range snap.Metrics {
		if series.Name != def.MetricName {
			continue
		}
		match := true
		for name, want := range def.Labels {
			if series.Labels[name] != want {
				match = false
				break
			}
		}
		if match {
			out = append(out, series)
		}
	}
	return out
}

// singleHistogram menggabungkan semua series yang cocok dengan selektor
// menjadi satu agregat histogram (count/sum/bucket counts dijumlahkan),
// karena selektor boleh menunjuk beberapa dimensi yang ingin diagregasi.
func singleHistogram(def SLODefinition, snap Snapshot) (MetricSnapshot, bool) {
	matched := matchingSeries(def, snap)
	if len(matched) == 0 || matched[0].Kind != MetricKindHistogram {
		return MetricSnapshot{}, false
	}
	agg := matched[0]
	agg.Labels = nil
	agg.Value = 0
	agg.BucketCounts = append([]uint64(nil), matched[0].BucketCounts...)
	for _, other := range matched[1:] {
		if other.Kind != MetricKindHistogram || !slices.Equal(other.BucketBounds, matched[0].BucketBounds) {
			// Bucket tak serasi tidak dapat diagregasi dengan benar;
			// nyatakan data kurang daripada diam-diam melewatkannya.
			return MetricSnapshot{}, false
		}
		agg.Count += other.Count
		agg.Sum += other.Sum
		for i := range agg.BucketCounts {
			if i < len(other.BucketCounts) {
				agg.BucketCounts[i] += other.BucketCounts[i]
			}
		}
	}
	return agg, true
}

// bucketP95 mengembalikan batas atas bucket pertama yang jumlah
// kumulatifnya mencapai sekurang-kurangnya 95% sampel. Ini estimasi
// p95 konservatif pada resolusi bucket, bukan interpolasi.
func bucketP95(series MetricSnapshot) (float64, bool) {
	if series.Count == 0 {
		return 0, false
	}
	threshold := 0.95 * float64(series.Count)
	var cumulative uint64
	for i, bound := range series.BucketBounds {
		if i < len(series.BucketCounts) {
			cumulative += series.BucketCounts[i]
		}
		if float64(cumulative) >= threshold {
			return bound, true
		}
	}
	// Sampel di bucket overflow +Inf: p95 tidak terhingga pada resolusi ini.
	return math.Inf(1), true
}

// EvaluateSLOs mengevaluasi definisi dalam urutan yang diberikan.
// Definisi tidak valid menghasilkan state unknown yang dilaporkan
// sebagai insufficient_data agar satu definisi rusak tidak menggagalkan
// evaluasi sisanya; pemanggil yang ingin validasi ketat memeriksa
// Validate pada definisi terlebih dahulu.
func EvaluateSLOs(defs []SLODefinition, in SLOInputs) []SLOEvaluation {
	out := make([]SLOEvaluation, 0, len(defs))
	for _, def := range defs {
		if err := def.Validate(); err != nil {
			out = append(out, SLOEvaluation{Name: def.Name, Kind: def.Kind, Objective: def.Objective, State: SLOStateInsufficientData, Unit: "unknown"})
			continue
		}
		out = append(out, EvaluateSLO(def, in))
	}
	return out
}

// ReferenceSLOs adalah katalog contoh yang didokumentasikan sebagai
// titik awal deployment, bukan jaminan universal: ambang objektifnya
// adalah contoh yang harus disesuaikan operator dengan beban, anggaran,
// dan konsekuensi pelanggarannya sendiri.
func ReferenceSLOs() []SLODefinition {
	return []SLODefinition{
		{
			Name: "gateway_error_rate", Kind: SLOKindErrorRate,
			Description:   "Gateway requests ending in error divided by completed outcomes.",
			MetricName:    "gotorch_gateway_requests_total",
			Objective:     0.01,
			WindowSeconds: 3600,
		},
		{
			Name: "gateway_latency_avg", Kind: SLOKindLatencyAvg,
			Description:   "Average gateway request duration across operations.",
			MetricName:    "gotorch_gateway_request_duration_seconds",
			Objective:     2.0,
			WindowSeconds: 3600,
		},
		{
			Name: "gateway_latency_p95", Kind: SLOKindLatencyP95Bucket,
			Description:   "Bucket-resolution p95 gateway request duration across operations.",
			MetricName:    "gotorch_gateway_request_duration_seconds",
			Objective:     5.0,
			WindowSeconds: 3600,
		},
		{
			Name: "queue_saturation", Kind: SLOKindQueueSaturation,
			Description:   "Deepest queue utilization across reported queues.",
			Objective:     0.8,
			WindowSeconds: 600,
		},
		{
			Name: "worker_availability", Kind: SLOKindWorkerAvailability,
			Description:   "Ready workers divided by registered workers.",
			Objective:     0.99,
			WindowSeconds: 600,
		},
		{
			Name: "resident_memory_budget", Kind: SLOKindMemoryBudget,
			Description:   "Process resident set against a 2 GiB deployment budget.",
			Component:     MemoryComponentResidentSet,
			Objective:     0.9,
			BudgetBytes:   2 << 30,
			WindowSeconds: 600,
		},
	}
}
