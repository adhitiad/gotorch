package observability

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
