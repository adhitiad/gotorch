package observability

import (
	"fmt"
	"math"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// AlertSeverity adalah tingkat sinyal alert.
type AlertSeverity string

const (
	AlertWarning  AlertSeverity = "warning"
	AlertCritical AlertSeverity = "critical"
)

func (s AlertSeverity) Valid() bool {
	switch s {
	case AlertWarning, AlertCritical:
		return true
	}
	return false
}

func (s AlertSeverity) String() string {
	if s.Valid() {
		return string(s)
	}
	return "unknown"
}

// AlertState adalah keadaan sinyal: pending (melanggar tetapi belum
// cukup lama), firing (sudah cukup lama), atau resolved (baru saja
// pulih setelah sebelumnya tracked).
type AlertState string

const (
	AlertPending  AlertState = "pending"
	AlertFiring   AlertState = "firing"
	AlertResolved AlertState = "resolved"
)

func (s AlertState) Valid() bool {
	switch s {
	case AlertPending, AlertFiring, AlertResolved:
		return true
	}
	return false
}

func (s AlertState) String() string {
	if s.Valid() {
		return string(s)
	}
	return "unknown"
}

// AlertRule adalah ambang deployment untuk satu SLO: nilai indikator
// pada atau melewati Warning/Critical (arah mengikuti jenis SLO)
// menaikkan sinyal dengan tingkat itu setelah For berlalu. Ambang
// adalah konfigurasi deployment — nilai referensi pada
// ReferenceAlertRules adalah contoh dokumentasi, bukan jaminan
// universal apa pun.
type AlertRule struct {
	Name     string        `json:"name"`
	SLOName  string        `json:"slo_name"`
	Warning  float64       `json:"warning"`
	Critical float64       `json:"critical"`
	For      time.Duration `json:"for"`
}

// Validate memeriksa rule terhadap jenis SLO-nya: ambang terurut benar
// menurut arah jenis, terhingga, dan (untuk jenis rasio) dalam [0,1].
func (r AlertRule) Validate(kind SLOKind) error {
	if !validComponent(r.Name) {
		return fmt.Errorf("%w: alert rule name must be a bounded token", errs.ErrInvalidArgument)
	}
	if !validComponent(r.SLOName) {
		return fmt.Errorf("%w: alert rule SLO name must be a bounded token", errs.ErrInvalidArgument)
	}
	if !kind.Valid() {
		return fmt.Errorf("%w: unknown SLO kind for alert rule", errs.ErrInvalidArgument)
	}
	if math.IsNaN(r.Warning) || math.IsInf(r.Warning, 0) || math.IsNaN(r.Critical) || math.IsInf(r.Critical, 0) {
		return fmt.Errorf("%w: alert thresholds must be finite", errs.ErrInvalidArgument)
	}
	if r.For < 0 {
		return fmt.Errorf("%w: alert rule duration must not be negative", errs.ErrInvalidArgument)
	}
	switch kind {
	case SLOKindErrorRate, SLOKindQueueSaturation, SLOKindWorkerAvailability, SLOKindMemoryBudget:
		if r.Warning < 0 || r.Warning > 1 || r.Critical < 0 || r.Critical > 1 {
			return fmt.Errorf("%w: ratio alert thresholds must be between 0 and 1", errs.ErrInvalidArgument)
		}
	default:
		if r.Warning <= 0 || r.Critical <= 0 {
			return fmt.Errorf("%w: latency alert thresholds must be positive", errs.ErrInvalidArgument)
		}
	}
	if kind.lowerIsBetter() {
		if !(r.Warning < r.Critical) {
			return fmt.Errorf("%w: warning threshold must be below critical for lower-is-better SLOs", errs.ErrInvalidArgument)
		}
	} else if !(r.Warning > r.Critical) {
		return fmt.Errorf("%w: warning threshold must be above critical for worker availability", errs.ErrInvalidArgument)
	}
	return nil
}

// AlertSignal adalah satu sinyal hasil evaluasi alert pada satu
// panggilan Evaluate. Nilai Value adalah nilai indikator SLO saat
// sinyal dibuat (kosong untuk resolved tanpa nilai kini).
type AlertSignal struct {
	Rule     string        `json:"rule"`
	SLOName  string        `json:"slo_name"`
	Severity AlertSeverity `json:"severity"`
	State    AlertState    `json:"state"`
	Value    *float64      `json:"value,omitempty"`
	Since    time.Time     `json:"since"`
}

// AlertEvaluator menahan timer pending antar-panggilan Evaluate.
// Pemanggilan evaluate diasumsikan berasal dari satu goroutine
// pengumpul secara berkala; struktur ini aman untuk pemanggilan
// konkuren, tetapi urutan waktu tetap ditentukan jam yang disuntikkan.
type AlertEvaluator struct {
	mu     sync.Mutex
	nowFn  func() time.Time
	active map[string]activeAlert
}

type activeAlert struct {
	severity AlertSeverity
	since    time.Time
	firing   bool
}

// NewAlertEvaluator membuat evaluator dengan sumber waktu pilihan
// pemanggil (default time.Now).
func NewAlertEvaluator(now func() time.Time) *AlertEvaluator {
	if now == nil {
		now = time.Now
	}
	return &AlertEvaluator{nowFn: now, active: make(map[string]activeAlert)}
}

// Evaluate memperbarui state alert dari evaluasi SLO terkini dan
// mengembalikan sinyal yang berubah pada panggilan ini (pending baru,
// firing yang jatuh tempo, eskalasi severity, dan resolved sekali
// per pelanggaran yang pulih). Rule yang SLO-nya tidak ada di defs
// atau evaluasinya insufficient_data diabaikan tanpa mengubah timer
// yang ada, kecuali rule yang SLO-nya hilang dari defs sama sekali
// dibersihkan senyap.
func (e *AlertEvaluator) Evaluate(rules []AlertRule, defs []SLODefinition, evals []SLOEvaluation) ([]AlertSignal, error) {
	if e == nil {
		return nil, fmt.Errorf("%w: nil alert evaluator", errs.ErrInvalidArgument)
	}
	defByName := make(map[string]SLODefinition, len(defs))
	for _, def := range defs {
		if err := def.Validate(); err != nil {
			return nil, err
		}
		if _, dup := defByName[def.Name]; dup {
			return nil, fmt.Errorf("%w: duplicate SLO definition %q", errs.ErrInvalidArgument, def.Name)
		}
		defByName[def.Name] = def
	}
	seenRule := make(map[string]struct{}, len(rules))
	for _, rule := range rules {
		def, ok := defByName[rule.SLOName]
		if !ok {
			return nil, fmt.Errorf("%w: alert rule references unknown SLO", errs.ErrInvalidArgument)
		}
		if err := rule.Validate(def.Kind); err != nil {
			return nil, err
		}
		if _, dup := seenRule[rule.Name]; dup {
			return nil, fmt.Errorf("%w: duplicate alert rule name", errs.ErrInvalidArgument)
		}
		seenRule[rule.Name] = struct{}{}
	}
	evalByName := make(map[string]SLOEvaluation, len(evals))
	for _, ev := range evals {
		evalByName[ev.Name] = ev
	}
	now := e.nowFn().UTC()
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.active == nil {
		e.active = make(map[string]activeAlert)
	}
	// Rule yang tidak lagi ada dalam daftar dibersihkan: tanpa ini entri
	// active (“sejak/firing”) bocor selamanya dan rule yang ditambah lagi
	// nanti mewarisi timer basi.
	for name := range e.active {
		if _, present := seenRule[name]; !present {
			delete(e.active, name)
		}
	}
	var signals []AlertSignal
	for _, rule := range rules {
		def := defByName[rule.SLOName]
		ev, reported := evalByName[rule.SLOName]
		tracked, known := e.active[rule.Name]
		if !reported || ev.State == SLOStateInsufficientData {
			continue
		}
		severity, breaching := alertSeverityFor(rule, def.Kind, ev)
		if !breaching {
			if known {
				signals = append(signals, AlertSignal{
					Rule: rule.Name, SLOName: rule.SLOName,
					Severity: tracked.severity, State: AlertResolved,
					Value: ev.Value, Since: tracked.since,
				})
				delete(e.active, rule.Name)
			}
			continue
		}
		if !known || tracked.severity != severity {
			// Pelanggaran baru atau eskalasi: timer dimulai ulang.
			firing := rule.For <= 0
			e.active[rule.Name] = activeAlert{severity: severity, since: now, firing: firing}
			state := AlertPending
			if firing {
				state = AlertFiring
			}
			signals = append(signals, AlertSignal{
				Rule: rule.Name, SLOName: rule.SLOName,
				Severity: severity, State: state, Value: ev.Value, Since: now,
			})
			continue
		}
		// Sudah tracked pada severity yang sama: promosi pending ke
		// firing tepat sekali begitu durasi For berlalu.
		if !tracked.firing && rule.For > 0 && now.Sub(tracked.since) >= rule.For {
			tracked.firing = true
			e.active[rule.Name] = tracked
			signals = append(signals, AlertSignal{
				Rule: rule.Name, SLOName: rule.SLOName,
				Severity: severity, State: AlertFiring, Value: ev.Value, Since: tracked.since,
			})
		}
	}
	return signals, nil
}

func alertSeverityFor(rule AlertRule, kind SLOKind, ev SLOEvaluation) (AlertSeverity, bool) {
	value := math.Inf(1)
	if kind.lowerIsBetter() {
		value = math.Inf(-1)
	}
	if ev.Value != nil {
		value = *ev.Value
	} else if !ev.ExceedsScale {
		return "", false
	}
	if kind.lowerIsBetter() {
		switch {
		case value >= rule.Critical:
			return AlertCritical, true
		case value >= rule.Warning:
			return AlertWarning, true
		default:
			return "", false
		}
	}
	switch {
	case value <= rule.Critical:
		return AlertCritical, true
	case value <= rule.Warning:
		return AlertWarning, true
	default:
		return "", false
	}
}

// ReferenceAlertRules adalah ambang contoh yang mendampingi
// ReferenceSLOs. Nilai ini adalah titik awal dokumentasi: operator
// wajib menyesuaikannya dengan beban dan konsekuensi di deploymentnya
// sendiri; tidak ada angka di sini yang merupakan jaminan.
func ReferenceAlertRules() []AlertRule {
	return []AlertRule{
		{Name: "gateway_error_rate_high", SLOName: "gateway_error_rate", Warning: 0.02, Critical: 0.05, For: 5 * time.Minute},
		{Name: "gateway_latency_high", SLOName: "gateway_latency_p95", Warning: 3.0, Critical: 5.0, For: 5 * time.Minute},
		{Name: "queue_saturation_high", SLOName: "queue_saturation", Warning: 0.8, Critical: 0.95, For: time.Minute},
		{Name: "worker_availability_low", SLOName: "worker_availability", Warning: 0.99, Critical: 0.9, For: time.Minute},
		{Name: "resident_memory_high", SLOName: "resident_memory_budget", Warning: 0.85, Critical: 0.95, For: 5 * time.Minute},
	}
}
