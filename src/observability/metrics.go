package observability

import (
	"fmt"
	"math"
	"strings"
	"unicode/utf8"

	"github.com/adhitiad/gotorch/src/errs"
)

// Batas atas definisi metrik. Registry menolak definisi yang melampaui
// batas ini; batas default yang dipakai registry lokal ada di registry.go.
const (
	MaxMetricNameLength    = 128
	MaxMetricDescription   = 256
	MaxLabelsPerMetric     = 8
	MaxLabelValuesPerLabel = 64
	MaxLabelNameLength     = 32
	MaxLabelValueLength    = 64
	MaxHistogramBuckets    = 32
)

// MetricKind adalah jenis metrik terukur yang didukung kontrak T21.1.
type MetricKind string

const (
	MetricKindCounter   MetricKind = "counter"
	MetricKindGauge     MetricKind = "gauge"
	MetricKindHistogram MetricKind = "histogram"
)

// Valid melaporkan jenis termasuk himpunan tertutup di atas.
func (k MetricKind) Valid() bool {
	switch k {
	case MetricKindCounter, MetricKindGauge, MetricKindHistogram:
		return true
	default:
		return false
	}
}

// String mengembalikan nilai jenis; nilai tak dikenal dilaporkan "unknown".
func (k MetricKind) String() string {
	if k.Valid() {
		return string(k)
	}
	return "unknown"
}

// LabelSpec adalah satu dimensi label dengan himpunan nilai tertutup.
// Setiap series wajib mengisi label ini dengan salah satu nilai yang
// terdaftar; nilai bebas dari pemanggil tidak pernah diterima.
type LabelSpec struct {
	Name   string
	Values []string
}

// MetricDefinition adalah definisi statis satu nama metrik: jenis,
// deskripsi, satuan, skema label tertutup, dan bucket histogram.
type MetricDefinition struct {
	Name        string
	Kind        MetricKind
	Description string
	Unit        string
	Labels      []LabelSpec
	Buckets     []float64
}

// Validate memeriksa definisi aman didaftarkan: nama berprefix gotorch_
// dan terbatas, deskripsi statis terbatas tanpa kontrol, label unik
// dengan nama bukan identifier terlarang dan nilai token tertutup,
// bucket histogram naik ketat dalam batas. Nilai yang ditolak tidak
// pernah dikutip di pesan error.
func (d MetricDefinition) Validate() error {
	if !validMetricName(d.Name) {
		return fmt.Errorf("%w: metric name must use the gotorch_ prefix and bounded snake_case", errs.ErrInvalidArgument)
	}
	if !d.Kind.Valid() {
		return fmt.Errorf("%w: unknown metric kind", errs.ErrInvalidArgument)
	}
	if len(d.Description) == 0 || len(d.Description) > MaxMetricDescription || !utf8.ValidString(d.Description) || hasControl(d.Description) {
		return fmt.Errorf("%w: metric description is missing, oversized, or contains control characters", errs.ErrInvalidArgument)
	}
	if d.Unit != "" && !validToken(d.Unit, 32, true) {
		return fmt.Errorf("%w: metric unit must be a bounded snake_case token", errs.ErrInvalidArgument)
	}
	if len(d.Labels) > MaxLabelsPerMetric {
		return fmt.Errorf("%w: metric declares too many labels", errs.ErrInvalidArgument)
	}
	seen := make(map[string]struct{}, len(d.Labels))
	for _, label := range d.Labels {
		if err := validateLabelSpec(label); err != nil {
			return err
		}
		if _, dup := seen[label.Name]; dup {
			return fmt.Errorf("%w: duplicate metric label name", errs.ErrInvalidArgument)
		}
		seen[label.Name] = struct{}{}
	}
	if d.Kind == MetricKindHistogram {
		if len(d.Buckets) == 0 || len(d.Buckets) > MaxHistogramBuckets {
			return fmt.Errorf("%w: histogram requires between 1 and %d buckets", errs.ErrInvalidArgument, MaxHistogramBuckets)
		}
		for i, bound := range d.Buckets {
			if math.IsNaN(bound) || math.IsInf(bound, 0) || bound < 0 {
				return fmt.Errorf("%w: histogram bucket bounds must be finite and non-negative", errs.ErrInvalidArgument)
			}
			if i > 0 && bound <= d.Buckets[i-1] {
				return fmt.Errorf("%w: histogram bucket bounds must strictly increase", errs.ErrInvalidArgument)
			}
		}
	} else if len(d.Buckets) != 0 {
		return fmt.Errorf("%w: only histograms may declare buckets", errs.ErrInvalidArgument)
	}
	return nil
}

func validateLabelSpec(label LabelSpec) error {
	if !validToken(label.Name, MaxLabelNameLength, true) {
		return fmt.Errorf("%w: metric label name must be bounded snake_case", errs.ErrInvalidArgument)
	}
	if isReservedLabelName(label.Name) {
		return fmt.Errorf("%w: metric label name is reserved for correlation identifiers or payload data", errs.ErrInvalidArgument)
	}
	if len(label.Values) == 0 || len(label.Values) > MaxLabelValuesPerLabel {
		return fmt.Errorf("%w: metric label requires a bounded closed value set", errs.ErrInvalidArgument)
	}
	seen := make(map[string]struct{}, len(label.Values))
	for _, value := range label.Values {
		if !validToken(value, MaxLabelValueLength, false) {
			return fmt.Errorf("%w: metric label values must be bounded tokens", errs.ErrInvalidArgument)
		}
		if _, dup := seen[value]; dup {
			return fmt.Errorf("%w: duplicate metric label value", errs.ErrInvalidArgument)
		}
		seen[value] = struct{}{}
	}
	return nil
}

// isReservedLabelName menolak nama label yang akan mengubah identifier
// korelasi bercardinality tinggi atau konten payload menjadi dimensi
// metrik. Label metrik hanya boleh berisi dimensi enum lingkungan.
func isReservedLabelName(name string) bool {
	switch name {
	case "correlation_id", "request_id", "session_id", "tenant_id",
		"worker_id", "run_id", "workflow_run_id", "distributed_run_id",
		"trace_id", "span_id", "model_id", "model_revision",
		"user_id", "key_id", "prompt", "completion", "document",
		"document_id", "message", "text", "payload", "secret":
		return true
	default:
		return false
	}
}

func validMetricName(name string) bool {
	if len(name) < len("gotorch_x") || len(name) > MaxMetricNameLength {
		return false
	}
	if !strings.HasPrefix(name, "gotorch_") {
		return false
	}
	return validToken(name, MaxMetricNameLength, true)
}

// validToken memeriksa token ASCII terbatas. lowerOnly menuntut huruf
// kecil pada posisi huruf; nilai label mengizinkan huruf besar.
func validToken(s string, max int, lowerOnly bool) bool {
	if s == "" || len(s) > max {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case c >= 'a' && c <= 'z':
		case c >= '0' && c <= '9':
		case c >= 'A' && c <= 'Z' && !lowerOnly:
		case c == '_':
		case (c == '.' || c == '-') && !lowerOnly:
		default:
			return false
		}
	}
	return true
}

func hasControl(s string) bool {
	return strings.IndexFunc(s, func(r rune) bool { return r < 0x20 || r == 0x7f }) >= 0
}

func latencyBuckets() []float64 {
	// Bucket latensi detik standar; bucket +Inf selalu implisit.
	return []float64{0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60}
}

func outcomeLabels() LabelSpec {
	return LabelSpec{Name: "outcome", Values: []string{"success", "error", "cancelled"}}
}

func outcomeOrDeniedLabels() LabelSpec {
	return LabelSpec{Name: "outcome", Values: []string{"success", "error", "cancelled", "denied"}}
}

// DefaultDefinitions mengembalikan katalog metrik kontrak T21.1 untuk
// load, antrean, prefill, decode, cache, memori, retrieval, tool,
// gateway, worker RPC, dan workflow. Salinan baru dibuat pada setiap
// panggilan sehingga pemanggil bebas mengubahnya. Identifier korelasi
// (request/session/tenant/model/worker) tidak pernah menjadi label.
func DefaultDefinitions() []MetricDefinition {
	queue := LabelSpec{Name: "queue", Values: []string{"gateway", "session", "workflow"}}
	cacheKind := LabelSpec{Name: "cache", Values: []string{"artifact", "prefix", "kv", "retrieval"}}
	memoryKind := LabelSpec{Name: "kind", Values: []string{"heap", "mapped", "resident", "kv_cache", "workspace"}}
	operation := LabelSpec{Name: "operation", Values: []string{"chat", "embeddings"}}
	loadOutcome := outcomeLabels()
	deniedOutcome := outcomeOrDeniedLabels()
	return []MetricDefinition{
		{Name: "gotorch_model_load_total", Kind: MetricKindCounter, Description: "Model loads by outcome.", Unit: "requests", Labels: []LabelSpec{loadOutcome}},
		{Name: "gotorch_model_load_duration_seconds", Kind: MetricKindHistogram, Description: "Model load duration by outcome.", Unit: "seconds", Labels: []LabelSpec{loadOutcome}, Buckets: latencyBuckets()},
		{Name: "gotorch_queue_depth", Kind: MetricKindGauge, Description: "Current queued requests by queue.", Unit: "items", Labels: []LabelSpec{queue}},
		{Name: "gotorch_queue_wait_seconds", Kind: MetricKindHistogram, Description: "Queue wait duration by queue.", Unit: "seconds", Labels: []LabelSpec{queue}, Buckets: latencyBuckets()},
		{Name: "gotorch_queue_rejected_total", Kind: MetricKindCounter, Description: "Requests rejected by admission by queue.", Unit: "requests", Labels: []LabelSpec{queue}},
		{Name: "gotorch_prefill_duration_seconds", Kind: MetricKindHistogram, Description: "Prefill duration by outcome.", Unit: "seconds", Labels: []LabelSpec{loadOutcome}, Buckets: latencyBuckets()},
		{Name: "gotorch_decode_duration_seconds", Kind: MetricKindHistogram, Description: "Decode duration by outcome.", Unit: "seconds", Labels: []LabelSpec{loadOutcome}, Buckets: latencyBuckets()},
		{Name: "gotorch_generation_tokens_total", Kind: MetricKindCounter, Description: "Generated and consumed tokens by kind.", Unit: "tokens", Labels: []LabelSpec{{Name: "kind", Values: []string{"prefill", "decode"}}}},
		{Name: "gotorch_cache_events_total", Kind: MetricKindCounter, Description: "Cache events by cache kind and outcome.", Unit: "events", Labels: []LabelSpec{cacheKind, {Name: "outcome", Values: []string{"hit", "miss", "evict", "error"}}}},
		{Name: "gotorch_cache_bytes", Kind: MetricKindGauge, Description: "Current cache bytes by cache kind.", Unit: "bytes", Labels: []LabelSpec{cacheKind}},
		{Name: "gotorch_memory_bytes", Kind: MetricKindGauge, Description: "Measured memory bytes by kind; mapped is not resident.", Unit: "bytes", Labels: []LabelSpec{memoryKind}},
		{Name: "gotorch_memory_allocations_total", Kind: MetricKindCounter, Description: "Memory allocations by kind.", Unit: "allocations", Labels: []LabelSpec{memoryKind}},
		{Name: "gotorch_retrieval_requests_total", Kind: MetricKindCounter, Description: "Retrieval requests by outcome.", Unit: "requests", Labels: []LabelSpec{loadOutcome}},
		{Name: "gotorch_retrieval_duration_seconds", Kind: MetricKindHistogram, Description: "Retrieval duration by outcome.", Unit: "seconds", Labels: []LabelSpec{loadOutcome}, Buckets: latencyBuckets()},
		{Name: "gotorch_retrieval_hits", Kind: MetricKindHistogram, Description: "Retrieved hits per request by outcome.", Unit: "hits", Labels: []LabelSpec{loadOutcome}, Buckets: []float64{0, 1, 2, 3, 5, 8, 13, 21, 34, 55, 100}},
		{Name: "gotorch_tool_calls_total", Kind: MetricKindCounter, Description: "Tool calls by outcome.", Unit: "calls", Labels: []LabelSpec{deniedOutcome}},
		{Name: "gotorch_tool_duration_seconds", Kind: MetricKindHistogram, Description: "Tool execution duration by outcome.", Unit: "seconds", Labels: []LabelSpec{deniedOutcome}, Buckets: latencyBuckets()},
		{Name: "gotorch_gateway_requests_total", Kind: MetricKindCounter, Description: "Gateway requests by operation and outcome.", Unit: "requests", Labels: []LabelSpec{operation, deniedOutcome}},
		{Name: "gotorch_gateway_request_duration_seconds", Kind: MetricKindHistogram, Description: "Gateway request duration by operation and outcome.", Unit: "seconds", Labels: []LabelSpec{operation, deniedOutcome}, Buckets: latencyBuckets()},
		{Name: "gotorch_worker_rpc_requests_total", Kind: MetricKindCounter, Description: "Worker RPC requests by outcome.", Unit: "requests", Labels: []LabelSpec{deniedOutcome}},
		{Name: "gotorch_worker_rpc_duration_seconds", Kind: MetricKindHistogram, Description: "Worker RPC duration by outcome.", Unit: "seconds", Labels: []LabelSpec{deniedOutcome}, Buckets: latencyBuckets()},
		{Name: "gotorch_workflow_runs_total", Kind: MetricKindCounter, Description: "Workflow runs by outcome.", Unit: "runs", Labels: []LabelSpec{{Name: "outcome", Values: []string{"success", "error", "cancelled", "paused"}}}},
	}
}
