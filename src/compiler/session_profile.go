package compiler

import (
	"encoding/json"
	"fmt"
	"sort"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// Profile mengembalikan snapshot profil fase sesi saat ini.
func (s *Session) Profile() SessionProfile {
	if s == nil {
		return SessionProfile{Name: "compiler", State: "closed"}
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	profile := SessionProfile{
		Name:          s.name(),
		State:         s.state.String(),
		PlansCompiled: s.plansCompiled,
		CacheHits:     s.cacheHits,
		FailedRuns:    s.failedRuns,
		CompileLast:   s.compileLast,
		CompileTotal:  s.compileTotal,
		Runs:          s.totalRuns,
		LastRun:       cloneMetrics(s.lastMetrics),
	}
	if len(s.runDurations) > 0 {
		profile.ColdStart = s.runDurations[0]
	}
	warmupEnd := 1 + s.cfg.WarmupRuns
	if len(s.runDurations) > 1 && warmupEnd > 1 {
		end := warmupEnd
		if end > len(s.runDurations) {
			end = len(s.runDurations)
		}
		var sum time.Duration
		for _, d := range s.runDurations[1:end] {
			sum += d
		}
		profile.Warmup = sum / time.Duration(end-1)
	}
	if len(s.runDurations) > warmupEnd {
		samples := append([]time.Duration(nil), s.runDurations[warmupEnd:]...)
		sort.Slice(samples, func(i, j int) bool { return samples[i] < samples[j] })
		n := len(samples)
		if n%2 == 1 {
			profile.SteadyState = samples[n/2]
		} else {
			profile.SteadyState = (samples[n/2-1] + samples[n/2]) / 2
		}
	}
	return profile
}

// ProfileJSON mengembalikan profil sesi sebagai JSON machine-readable.
// Isinya hanya metadata waktu/ukuran/jumlah, tidak pernah nilai tensor.
func (s *Session) ProfileJSON() ([]byte, error) {
	if s == nil {
		return nil, fmt.Errorf("%w: nil session", errs.ErrInvalidArgument)
	}
	return json.Marshal(s.Profile())
}
