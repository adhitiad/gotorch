// Package main — observability_slo.go mengimplementasikan get_slo_summary
// TASK_47 T47.3: evaluasi SLO yang dikonfigurasi operator pada snapshot
// telemetri proses saat ini (registry metrik, health TASK_21, profil memori
// TASK_21) memakai evaluator observability.EvaluateSLOs existing. Tidak ada
// ambang yang diciptakan permukaan ini: ReferenceSLOs hanyalah contoh
// TASK_21 dan hanya berarti bila operator menyalinnya ke konfigurasi
// deployment sendiri. Data absen selalu insufficient_data, tidak pernah
// healthy.
package main

import (
	"context"
	"encoding/json"
	"time"

	"github.com/adhitiad/gotorch/src/observability"
)

// sloSummaryBasis menyatakan evaluasi dilakukan atas snapshot kumulatif /
// titik-waktu saat panggilan, bukan jendela bergulir terukur. Jendela pada
// definisi adalah jendela ambisi konfigurasi deployment.
const sloSummaryBasis = "snapshot_evaluation"

// sloSummaryUnavailableReason dipakai bila operator tidak mendeklarasikan
// SLO apa pun. Bukan kegagalan dan bukan status sehat.
const sloSummaryUnavailableReason = "no SLOs declared by operator"

// sloSummaryProjection adalah proyeksi satu hasil evaluasi SLO. Value
// dihilangkan bila data kurang atau p95 melampaui skala bucket.
type sloSummaryProjection struct {
	Name          string                 `json:"name"`
	Kind          observability.SLOKind  `json:"kind"`
	Description   string                 `json:"description,omitempty"`
	State         observability.SLOState `json:"state"`
	Value         *float64               `json:"value,omitempty"`
	Objective     float64                `json:"objective"`
	Unit          string                 `json:"unit"`
	WindowSeconds int                    `json:"window_seconds"`
	Source        string                 `json:"source"`
	ExceedsScale  bool                   `json:"exceeds_scale,omitempty"`
}

// sloSummaryResult adalah envelope respons get_slo_summary.
type sloSummaryResult struct {
	CollectedAt       time.Time              `json:"collected_at"`
	Basis             string                 `json:"basis"`
	Available         bool                   `json:"available"`
	UnavailableReason string                 `json:"unavailable_reason,omitempty"`
	SLOs              []sloSummaryProjection `json:"slos"`
}

// sloKindSource memetakan jenis SLO ke sumber pengukuran TASK_21-nya.
func sloKindSource(kind observability.SLOKind) string {
	switch kind {
	case observability.SLOKindQueueSaturation, observability.SLOKindWorkerAvailability:
		return "health"
	case observability.SLOKindMemoryBudget:
		return "memory"
	case observability.SLOKindErrorRate, observability.SLOKindLatencyAvg, observability.SLOKindLatencyP95Bucket:
		return "metrics"
	default:
		return "unknown"
	}
}

// sloExpectedUnit mengisi unit eksplisit bila evaluasi tidak menghasilkan
// nilai (data kurang): rasio untuk jenis rasio, unit metrik definisi
// TASK_21 untuk latensi, dan "unknown" sebagai penanda terakhir.
func sloExpectedUnit(def observability.SLODefinition, evaluatedUnit string) string {
	if evaluatedUnit != "" {
		return evaluatedUnit
	}
	switch def.Kind {
	case observability.SLOKindErrorRate, observability.SLOKindQueueSaturation,
		observability.SLOKindWorkerAvailability, observability.SLOKindMemoryBudget:
		return "ratio"
	case observability.SLOKindLatencyAvg, observability.SLOKindLatencyP95Bucket:
		for _, candidate := range observability.DefaultDefinitions() {
			if candidate.Name == def.MetricName && candidate.Unit != "" {
				return candidate.Unit
			}
		}
		return "seconds"
	default:
		return "unknown"
	}
}

// sloInputsForDefs membangun input evaluator hanya dari sumber yang benar
// benar dibutuhkan definisi terkonfigurasi: health hanya untuk SLO
// health, memori hanya untuk SLO memory_budget (menghindari biaya
// ReadMemStats pada panggilan tanpa kebutuhan), metrik hanya bila registry
// terikat dan ada definisi berbasis metrik. Kegagalan koleksi satu sumber
// meninggalkan input itu nil sehingga SLO terkait insufficient_data.
func (s *Server) sloInputsForDefs(defs []observability.SLODefinition) observability.SLOInputs {
	var inputs observability.SLOInputs
	needHealth, needMemory, needMetrics := false, false, false
	for _, def := range defs {
		switch sloKindSource(def.Kind) {
		case "health":
			needHealth = true
		case "memory":
			needMemory = true
		case "metrics":
			needMetrics = true
		}
	}
	if needMetrics && s.metricsRegistry != nil {
		inputs.Metrics = s.metricsRegistry.Snapshot()
	}
	if needHealth {
		if snap, err := s.collectRuntimeHealth(); err == nil {
			inputs.Health = &snap
		}
	}
	if needMemory {
		if profile, err := observability.CollectMemoryProfile(observability.MemoryInputs{}); err == nil {
			inputs.Memory = &profile
		}
	}
	return inputs
}

func (s *Server) callGetSLOSummary(ctx context.Context, rawArgs json.RawMessage) map[string]any {
	var args emptyArgs
	if err := strictUnmarshal(rawArgs, &args); err != nil {
		return toolTextResult("invalid arguments: "+err.Error(), true)
	}
	if !s.runtimeAllowed(ctx, "get_slo_summary") {
		return runtimeDeniedResult()
	}
	if observabilityCtxCancelled(ctx) {
		return toolTextResult(runtimeRequestCancelled, true)
	}
	defs := append([]observability.SLODefinition(nil), s.runtimePolicy.Config().SLODefinitions...)
	if len(defs) == 0 {
		return runtimeJSONResult(sloSummaryResult{
			CollectedAt:       time.Now().UTC(),
			Basis:             sloSummaryBasis,
			Available:         false,
			UnavailableReason: sloSummaryUnavailableReason,
			SLOs:              []sloSummaryProjection{},
		})
	}
	evaluations := observability.EvaluateSLOs(defs, s.sloInputsForDefs(defs))
	if len(evaluations) != len(defs) {
		// Kontrak EvaluateSLOs menjamin keseragaman panjang; penjaga ini
		// menutup panic indeks bila kontrak itu berubah diam-diam.
		return toolTextResult(runtimeObservabilityUnavailable, true)
	}
	slos := make([]sloSummaryProjection, 0, len(defs))
	for i, def := range defs {
		evaluation := evaluations[i]
		slos = append(slos, sloSummaryProjection{
			Name:          evaluation.Name,
			Kind:          evaluation.Kind,
			Description:   def.Description,
			State:         evaluation.State,
			Value:         evaluation.Value,
			Objective:     evaluation.Objective,
			Unit:          sloExpectedUnit(def, evaluation.Unit),
			WindowSeconds: def.WindowSeconds,
			Source:        sloKindSource(def.Kind),
			ExceedsScale:  evaluation.ExceedsScale,
		})
	}
	return runtimeJSONResult(sloSummaryResult{
		CollectedAt: time.Now().UTC(),
		Basis:       sloSummaryBasis,
		Available:   true,
		SLOs:        slos,
	})
}
