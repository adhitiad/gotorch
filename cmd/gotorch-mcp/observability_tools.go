// Package main — observability_tools.go mengimplementasikan alat MCP
// observabilitas baca-saja TASK_47 T47.1: get_runtime_health dan
// get_runtime_metrics. Keduanya memproyeksikan kontrak TASK_21 yang sudah ada
// (observability.CollectHealth dan observability.Registry) tanpa pipeline
// telemetri baru: health dibangun dari state MCP yang dimiliki adapter,
// metrik dibaca dari registry proses yang dicatat pada call site existing
// (auditedRuntimeCall dan hasil inferensi terbatasi).
package main

import (
	"context"
	"encoding/json"
	"sort"
	"time"

	"github.com/adhitiad/gotorch/src/observability"
)

// Batas dan basis metrik MCP TASK_47. Allowlist adalah subset
// DefaultDefinitions yang call site MCP existing benar-benar dapat catat
// secara jujur; metrik lain tidak pernah diiklankan oleh permukaan ini.
const (
	metricToolCallsTotal          = "gotorch_tool_calls_total"
	metricToolDurationSeconds     = "gotorch_tool_duration_seconds"
	metricGenerationTokensTotal   = "gotorch_generation_tokens_total"
	runtimeMetricsBasisCumulative = "cumulative_since_process_start"

	// runtimeFDCacheTTL membatasi frekuensi pemindaian /proc/self/fd oleh
	// get_runtime_health, mengikuti preceden gateway (5 detik).
	runtimeFDCacheTTL = 5 * time.Second

	// runtimeObservabilityUnavailable adalah kegagalan generik koleksi
	// observabilitas: tanpa jalur, nilai, atau detail internal.
	runtimeObservabilityUnavailable = "runtime observability unavailable"

	// runtimeRequestCancelled adalah respons batas pembatalan handler
	// observabilitas: diperiksa di gerbang handler sebelum kerja kueri.
	runtimeRequestCancelled = "request cancelled"
)

// observabilityCtxCancelled melaporkan konteks panggilan yang sudah
// dibatalkan pada batas handler (T47.4). Panggilan sinkron observabilitas
// pendek; pemeriksaan titik masuk ini adalah batas aman yang tersedia.
func observabilityCtxCancelled(ctx context.Context) bool {
	return ctx != nil && ctx.Err() != nil
}

var runtimeMetricAllowlist = []string{
	metricGenerationTokensTotal,
	metricToolCallsTotal,
	metricToolDurationSeconds,
}

// runtimeMetricDefinitions adalah indeks definisi TASK_21 allowlist yang
// dibangun sekali: kontrak definisi bersifat statis dan handler hanya
// membaca field-nya, jadi salinan baru per panggilan tidak diperlukan.
var runtimeMetricDefinitions = buildRuntimeMetricDefinitions()

func buildRuntimeMetricDefinitions() map[string]observability.MetricDefinition {
	definitions := make(map[string]observability.MetricDefinition, len(runtimeMetricAllowlist))
	allowed := make(map[string]struct{}, len(runtimeMetricAllowlist))
	for _, name := range runtimeMetricAllowlist {
		allowed[name] = struct{}{}
	}
	for _, def := range observability.DefaultDefinitions() {
		if _, ok := allowed[def.Name]; ok {
			definitions[def.Name] = def
		}
	}
	return definitions
}

// newRuntimeMetricsRegistry membuat registry metrik proses MCP dengan
// katalog default TASK_21. Kegagalan apa pun berarti registry nil:
// pencatatan menjadi no-op aman dan alat metrik melaporkan unavailable.
func newRuntimeMetricsRegistry() *observability.Registry {
	reg, err := observability.NewRegistry(observability.RegistryOptions{})
	if err != nil {
		return nil
	}
	if err := reg.RegisterDefaults(); err != nil {
		return nil
	}
	return reg
}

// recordRuntimeToolMetrics mencatat satu panggilan alat runtime ke registry
// proses secara best-effort. Kegagalan pencatatan tidak pernah mengubah
// hasil panggilan (Registry nil adalah no-op; error label/kind dibuang).
// Outcome memakai label tertutup definisi TASK_21 dan klasifikasi audit
// existing agar kedua permukaan tidak berbeda arti.
func (s *Server) recordRuntimeToolMetrics(tool string, result map[string]any, duration time.Duration) {
	if s == nil || s.metricsRegistry == nil {
		return
	}
	text, isError := toolResultParts(result)
	phase, _, _, reason, _ := classifyRuntimeAudit(text, isError)
	// Outcome metrik memakai semantik label definisi TASK_21, bukan
	// decision audit: hanya unauthorized/admission adalah denied,
	// cancelled tetap cancelled, dan kegagalan lain adalah error agar
	// SLO error_rate atas metrik ini dapat direkonsiliasi.
	var outcome string
	switch {
	case !isError:
		outcome = "success"
	case phase == observability.PhaseCancelled:
		outcome = "cancelled"
	case reason == "unauthorized" || reason == "admission_denied":
		outcome = "denied"
	default:
		outcome = "error"
	}
	labels := map[string]string{"outcome": outcome}
	_ = s.metricsRegistry.Inc(metricToolCallsTotal, labels)
	_ = s.metricsRegistry.Observe(metricToolDurationSeconds, labels, duration.Seconds())
	if tool == "run_bounded_inference" && !isError {
		var inferenceResult boundedInferenceResult
		if err := json.Unmarshal([]byte(text), &inferenceResult); err == nil && inferenceResult.TokensGenerated > 0 {
			// Hanya kind=decode yang terukur adapter; prefill tidak
			// pernah diestimasi (lihat audit T47.0 §4.2).
			_ = s.metricsRegistry.Add(metricGenerationTokensTotal,
				map[string]string{"kind": "decode"}, float64(inferenceResult.TokensGenerated))
		}
	}
}

// observabilityToolDefinitions adalah definisi alat T47.1. Metrik hanya
// diiklankan bila registry proses terikat; health adalah sinyal proses dan
// selalu tersedia untuk permukaan runtime yang terkonfigurasi.
func (s *Server) observabilityToolDefinitions() []map[string]any {
	definitions := []map[string]any{
		{
			"name":        "get_runtime_health",
			"description": "Report TASK_21 runtime health collected at call time: liveness, readiness, derived state and reason, goroutine count, file descriptors when the platform provides them, storage mappings, and measured inference queue depth. Read-only; MCP process does not own worker/session/cache dimensions and they are not projected.",
			"inputSchema": map[string]any{"type": "object", "properties": map[string]any{}, "additionalProperties": false},
		},
	}
	if s != nil && s.runStore != nil {
		definitions = append(definitions, map[string]any{
			"name":        "get_inference_run_summary",
			"description": "Retrieve metadata only (status, backend, timing, token counts, finish reason) for one earlier bounded inference run owned by the authenticated caller, by its opaque run_id from the synchronous run response. Read-only; prompt and generated content are never stored or returned, and other callers' runs are indistinguishable from unknown runs.",
			"inputSchema": map[string]any{
				"type":                 "object",
				"properties":           map[string]any{"run_id": map[string]any{"type": "string"}},
				"required":             []string{"run_id"},
				"additionalProperties": false,
			},
		})
	}
	if s != nil && s.auditRing != nil {
		definitions = append(definitions, map[string]any{
			"name":        "list_runtime_events",
			"description": "List this caller's recent sanitized MCP runtime audit events (tool, decision, reason, alias, timing) newest first, with bounded limit/offset pagination. Read-only; only events retained in this process for the authenticated caller are returned, and prompt/completion content, secrets, and file paths are never included.",
			"inputSchema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"limit":  map[string]any{"type": "integer", "minimum": 1, "maximum": maxRuntimeEventsLimit},
					"offset": map[string]any{"type": "integer", "minimum": 0, "maximum": maxRuntimeEventsOffset},
				},
				"additionalProperties": false,
			},
		})
	}
	if s != nil && s.metricsRegistry != nil {
		definitions = append(definitions, map[string]any{
			"name":        "get_runtime_metrics",
			"description": "Report bounded summaries of the MCP-process metrics recorded since process start (tool calls, tool duration, generated decode tokens): kind, unit, aggregation, collected-at time, and explicit availability. Missing instrumentation is reported available=false, never zero. Read-only; no label selectors or query expressions are accepted. The current call is recorded after its own snapshot is taken.",
			"inputSchema": map[string]any{"type": "object", "properties": map[string]any{}, "additionalProperties": false},
		})
	}
	definitions = append(definitions, map[string]any{
		"name":        "get_slo_summary",
		"description": "Evaluate only the SLOs declared in operator configuration against the current telemetry snapshot (cumulative metrics since process start, point-in-time health/memory). Each result reports state (met, breached, or insufficient_data), measured value when available, objective, unit, configured window, and measurement source. Absent or insufficient data is always insufficient_data, never met; no SLO thresholds are invented by this tool. Read-only.",
		"inputSchema": map[string]any{"type": "object", "properties": map[string]any{}, "additionalProperties": false},
	})
	return definitions
}

// cachedRuntimeFileDescriptors meng-cache hitungan FD sebentar agar
// get_runtime_health tidak memaksa pemindaian direktori OS pada setiap
// panggilan (preceden gateway).
func (s *Server) cachedRuntimeFileDescriptors() observability.FDInfo {
	now := time.Now()
	s.healthCacheMu.Lock()
	defer s.healthCacheMu.Unlock()
	if s.healthFDSet && now.Sub(s.healthFDAt) < runtimeFDCacheTTL {
		return s.healthFD
	}
	s.healthFD = observability.CollectFileDescriptors()
	s.healthFDAt = now
	s.healthFDSet = true
	return s.healthFD
}

// collectRuntimeHealth membangun snapshot TASK_21 dari state yang dimiliki
// adapter MCP. Dimensi yang tidak dimiliki proses (worker/session/cache)
// tidak dipasok dan tidak diproyeksikan oleh handler.
func (s *Server) collectRuntimeHealth() (observability.HealthSnapshot, error) {
	// Ready hanya dari alias allowlist policy: runtime yang terikat di
	// bawah nama lain (tidak mungkin lewat wiring produksi, mungkin lewat
	// konstruksi langsung) tidak boleh membuat permukaan ini mengaku ready.
	ready := false
	if s.runtimeModels != nil && s.runtimePolicy != nil {
		for _, alias := range s.runtimePolicy.Aliases() {
			if s.runtimeModels.Ready(alias) {
				ready = true
				break
			}
		}
	}
	fd := s.cachedRuntimeFileDescriptors()
	inputs := observability.HealthInputs{Ready: ready, FileDescriptors: &fd}
	if s.runtimeModels != nil {
		var aliases []string
		if s.runtimePolicy != nil {
			aliases = s.runtimePolicy.Aliases()
		}
		inputs.Queues = []observability.QueueSnapshot{{
			Name:     "inference",
			Depth:    s.runtimeModels.QueueDepth(aliases...),
			Capacity: 0,
		}}
	}
	return observability.CollectHealth(inputs)
}

// runtimeHealthProjection adalah proyeksi allowlist satu health snapshot.
// Field di luar daftar ini sengaja tidak terekspos (audit T47.0 §4.1).
type runtimeHealthProjection struct {
	CollectedAt     time.Time                     `json:"collected_at"`
	Liveness        observability.Liveness        `json:"liveness"`
	Readiness       observability.Readiness       `json:"readiness"`
	State           observability.HealthState     `json:"state"`
	Reason          observability.HealthReason    `json:"reason"`
	Degraded        bool                          `json:"degraded"`
	Draining        bool                          `json:"draining"`
	Goroutines      int                           `json:"goroutines"`
	FileDescriptors observability.FDInfo          `json:"file_descriptors"`
	Mappings        observability.MappingSnapshot `json:"mappings"`
	Queues          []observability.QueueSnapshot `json:"queues"`
	TruncatedQueues int                           `json:"truncated_queues"`
}

func (s *Server) callGetRuntimeHealth(ctx context.Context, rawArgs json.RawMessage) map[string]any {
	var args emptyArgs
	if err := strictUnmarshal(rawArgs, &args); err != nil {
		return toolTextResult("invalid arguments: "+err.Error(), true)
	}
	if !s.runtimeAllowed(ctx, "get_runtime_health") {
		return runtimeDeniedResult()
	}
	if observabilityCtxCancelled(ctx) {
		return toolTextResult(runtimeRequestCancelled, true)
	}
	snap, err := s.collectRuntimeHealth()
	if err != nil {
		return toolTextResult(runtimeObservabilityUnavailable, true)
	}
	queues := snap.Queues
	if queues == nil {
		queues = []observability.QueueSnapshot{}
	}
	return runtimeJSONResult(runtimeHealthProjection{
		CollectedAt:     snap.CollectedAt,
		Liveness:        snap.Liveness,
		Readiness:       snap.Readiness,
		State:           snap.State,
		Reason:          snap.Reason,
		Degraded:        snap.Degraded,
		Draining:        snap.Draining,
		Goroutines:      snap.Goroutines,
		FileDescriptors: snap.FileDescriptors,
		Mappings:        snap.Mappings,
		Queues:          queues,
		TruncatedQueues: snap.TruncatedQueues,
	})
}

// runtimeMetricSeriesProjection adalah proyeksi satu series pada kind-nya.
// Pointer dipakai agar field yang tidak berlaku untuk kind tampil absen,
// bukan nol yang dapat disalahbaca sebagai pengukuran.
type runtimeMetricSeriesProjection struct {
	Labels       map[string]string `json:"labels,omitempty"`
	Value        *float64          `json:"value,omitempty"`
	Count        *uint64           `json:"count,omitempty"`
	Sum          *float64          `json:"sum,omitempty"`
	BucketBounds []float64         `json:"bucket_bounds,omitempty"`
	BucketCounts []uint64          `json:"bucket_counts,omitempty"`
}

// runtimeMetricProjection adalah ringkasan satu metrik allowlist. Available
// membedakan definisi tanpa series tercatat dari series bernilai nol.
type runtimeMetricProjection struct {
	Name        string                          `json:"name"`
	Kind        observability.MetricKind        `json:"kind"`
	Unit        string                          `json:"unit,omitempty"`
	Description string                          `json:"description,omitempty"`
	Available   bool                            `json:"available"`
	Aggregation string                          `json:"aggregation"`
	Series      []runtimeMetricSeriesProjection `json:"series"`
}

// runtimeMetricsResult adalah envelope respons get_runtime_metrics.
type runtimeMetricsResult struct {
	CollectedAt time.Time                 `json:"collected_at"`
	Basis       string                    `json:"basis"`
	Metrics     []runtimeMetricProjection `json:"metrics"`
}

func runtimeMetricAggregation(kind observability.MetricKind) string {
	switch kind {
	case observability.MetricKindHistogram:
		return "cumulative_distribution"
	case observability.MetricKindGauge:
		return "point_in_time"
	default:
		return "cumulative_total"
	}
}

func projectMetricSeries(series observability.MetricSnapshot) runtimeMetricSeriesProjection {
	out := runtimeMetricSeriesProjection{Labels: series.Labels}
	switch series.Kind {
	case observability.MetricKindHistogram:
		count := series.Count
		sum := series.Sum
		out.Count = &count
		out.Sum = &sum
		out.BucketBounds = series.BucketBounds
		out.BucketCounts = series.BucketCounts
	default:
		value := series.Value
		out.Value = &value
	}
	return out
}

func (s *Server) callGetRuntimeMetrics(ctx context.Context, rawArgs json.RawMessage) map[string]any {
	var args emptyArgs
	if err := strictUnmarshal(rawArgs, &args); err != nil {
		return toolTextResult("invalid arguments: "+err.Error(), true)
	}
	if !s.runtimeAllowed(ctx, "get_runtime_metrics") {
		return runtimeDeniedResult()
	}
	if observabilityCtxCancelled(ctx) {
		return toolTextResult(runtimeRequestCancelled, true)
	}
	definitions := runtimeMetricDefinitions
	var seriesByName map[string][]observability.MetricSnapshot
	if s.metricsRegistry != nil {
		seriesByName = make(map[string][]observability.MetricSnapshot)
		for _, series := range s.metricsRegistry.Snapshot().Metrics {
			seriesByName[series.Name] = append(seriesByName[series.Name], series)
		}
	}
	names := append([]string(nil), runtimeMetricAllowlist...)
	sort.Strings(names)
	metrics := make([]runtimeMetricProjection, 0, len(names))
	for _, name := range names {
		def := definitions[name]
		series := seriesByName[name]
		projected := make([]runtimeMetricSeriesProjection, 0, len(series))
		for _, item := range series {
			projected = append(projected, projectMetricSeries(item))
		}
		metrics = append(metrics, runtimeMetricProjection{
			Name:        name,
			Kind:        def.Kind,
			Unit:        def.Unit,
			Description: def.Description,
			Available:   len(series) > 0,
			Aggregation: runtimeMetricAggregation(def.Kind),
			Series:      projected,
		})
	}
	return runtimeJSONResult(runtimeMetricsResult{
		CollectedAt: time.Now().UTC(),
		Basis:       runtimeMetricsBasisCumulative,
		Metrics:     metrics,
	})
}
