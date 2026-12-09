package observability

import (
	"sort"
	"time"
)

// TimingBasisSpans menyatakan ringkasan timing diturunkan dari
// timestamp span yang tercatat, bukan dari pengukuran tambahan.
const TimingBasisSpans = "span_timestamps"

// StageTiming adalah agregat durasi satu stage dari span selesai.
type StageTiming struct {
	Stage Stage         `json:"stage"`
	Count int           `json:"count"`
	Total time.Duration `json:"total"`
	Avg   time.Duration `json:"avg"`
	Max   time.Duration `json:"max"`
}

// TimingSummary meringkas waktu muat model, waktu-token-pertama (TTFT),
// dan latensi antar-token dari satu himpunan span selesai. TTFT adalah
// selang dari mulai span tokenize/prefill pertama sampai span decode
// pertama selesai; latensi antar-token adalah selang antar mulai span
// decode berurutan. Keduanya turunan timestamp span, bukan pengukuran
// baru, dan dinyatakan lewat Basis.
type TimingSummary struct {
	Basis           string         `json:"basis"`
	SpanCount       int            `json:"span_count"`
	Stages          []StageTiming  `json:"stages,omitempty"`
	Load            *StageTiming   `json:"load,omitempty"`
	TTFT            *time.Duration `json:"ttft,omitempty"`
	InterTokenCount int            `json:"inter_token_count"`
	InterTokenAvg   *time.Duration `json:"inter_token_avg,omitempty"`
	InterTokenMax   *time.Duration `json:"inter_token_max,omitempty"`
}

// SummarizeSpans meringkas span selesai per stage dengan urutan
// deterministik (nama stage). Record dengan stage tidak valid atau
// waktu terbalik dilewati; sisanya diperlakukan apa adanya.
func SummarizeSpans(records []SpanRecord) TimingSummary {
	valid := make([]SpanRecord, 0, len(records))
	for _, rec := range records {
		if !rec.Stage.Valid() || rec.EndedAt.Before(rec.StartedAt) {
			continue
		}
		valid = append(valid, rec)
	}
	sort.Slice(valid, func(i, j int) bool {
		if !valid[i].StartedAt.Equal(valid[j].StartedAt) {
			return valid[i].StartedAt.Before(valid[j].StartedAt)
		}
		return valid[i].EndedAt.Before(valid[j].EndedAt)
	})
	summary := TimingSummary{Basis: TimingBasisSpans, SpanCount: len(valid)}
	byStage := make(map[Stage]*StageTiming)
	for _, rec := range valid {
		st := byStage[rec.Stage]
		if st == nil {
			st = &StageTiming{Stage: rec.Stage}
			byStage[rec.Stage] = st
		}
		st.Count++
		st.Total += rec.Duration
		if rec.Duration > st.Max {
			st.Max = rec.Duration
		}
	}
	stages := make([]StageTiming, 0, len(byStage))
	for _, st := range byStage {
		if st.Count > 0 {
			st.Avg = st.Total / time.Duration(st.Count)
		}
		stages = append(stages, *st)
	}
	sort.Slice(stages, func(i, j int) bool { return stages[i].Stage < stages[j].Stage })
	summary.Stages = stages
	for i := range stages {
		if stages[i].Stage == StageModelLoad {
			load := stages[i]
			summary.Load = &load
			break
		}
	}
	summary.TTFT = computeTTFT(valid)
	summary.InterTokenCount, summary.InterTokenAvg, summary.InterTokenMax = computeInterToken(valid)
	return summary
}

func computeTTFT(sorted []SpanRecord) *time.Duration {
	var firstDecode *SpanRecord
	var start time.Time
	for i := range sorted {
		rec := &sorted[i]
		switch rec.Stage {
		case StageDecode:
			if firstDecode == nil {
				firstDecode = rec
			}
		case StageTokenize, StagePrefill:
			if start.IsZero() || rec.StartedAt.Before(start) {
				start = rec.StartedAt
			}
		}
	}
	if firstDecode == nil {
		return nil
	}
	if start.IsZero() {
		start = firstDecode.StartedAt
	}
	ttft := firstDecode.EndedAt.Sub(start)
	if ttft < 0 {
		ttft = 0
	}
	return &ttft
}

func computeInterToken(sorted []SpanRecord) (int, *time.Duration, *time.Duration) {
	var decodeStarts []time.Time
	for _, rec := range sorted {
		if rec.Stage == StageDecode {
			decodeStarts = append(decodeStarts, rec.StartedAt)
		}
	}
	if len(decodeStarts) < 2 {
		return 0, nil, nil
	}
	var total, max time.Duration
	for i := 1; i < len(decodeStarts); i++ {
		gap := decodeStarts[i].Sub(decodeStarts[i-1])
		if gap < 0 {
			gap = 0
		}
		total += gap
		if gap > max {
			max = gap
		}
	}
	count := len(decodeStarts) - 1
	avg := total / time.Duration(count)
	return count, &avg, &max
}
