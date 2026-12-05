package compiler

import (
	"fmt"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/compute"
)

// TestAutotunerPicksFastestMedian membuktikan item 6/8: autotuner terbatas
// dengan warm-up + pengukuran berulang memilih median tercepat, dan
// nonaktif berarti deterministik tanpa pengukuran.
func TestAutotunerPicksFastestMedian(t *testing.T) {
	candidates := []TuningCandidate{
		{Name: "a", Backend: compute.BackendReference, MaxWorkers: 1},
		{Name: "b", Backend: compute.BackendReference, MaxWorkers: 1},
		{Name: "c", Backend: compute.BackendReference, MaxWorkers: 1},
	}
	at := &Autotuner{Enabled: true, Warmup: 1, Repetitions: 5, Candidates: candidates}
	durations := map[string][]time.Duration{
		"a": {100 * time.Microsecond, 90 * time.Microsecond, 110 * time.Microsecond, 95 * time.Microsecond, 105 * time.Microsecond},
		"b": {50 * time.Microsecond, 48 * time.Microsecond, 52 * time.Microsecond, 49 * time.Microsecond, 51 * time.Microsecond},
		"c": {200 * time.Microsecond, 190 * time.Microsecond, 210 * time.Microsecond, 195 * time.Microsecond, 205 * time.Microsecond},
	}
	calls := map[string]int{}
	best, err := at.Tune(func(c TuningCandidate) (time.Duration, error) {
		idx := calls[c.Name]
		calls[c.Name]++
		seq := durations[c.Name]
		if idx >= len(seq) {
			return seq[len(seq)-1], nil
		}
		return seq[idx], nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if best.Name != "b" {
		t.Fatalf("autotuner picked %q, want b (fastest median)", best.Name)
	}
	for _, c := range candidates {
		if calls[c.Name] != 6 {
			t.Fatalf("candidate %s called %d times, want 6 (1 warmup + 5 measured)", c.Name, calls[c.Name])
		}
	}

	off := &Autotuner{Enabled: false, Candidates: candidates}
	called := false
	def, err := off.Tune(func(TuningCandidate) (time.Duration, error) {
		called = true
		return time.Microsecond, nil
	})
	if err != nil || called {
		t.Fatalf("disabled autotuner must not measure: called=%v err=%v", called, err)
	}
	if def != candidates[0] {
		t.Fatalf("disabled autotuner default = %+v, want %+v", def, candidates[0])
	}

	many := make([]TuningCandidate, maxTuningCandidates+1)
	for i := range many {
		many[i] = TuningCandidate{Name: fmt.Sprintf("c%d", i)}
	}
	tooMany := &Autotuner{Enabled: true, Candidates: many}
	if _, err := tooMany.Tune(func(TuningCandidate) (time.Duration, error) { return time.Microsecond, nil }); err == nil {
		t.Fatal("autotuner must reject candidate lists above the bound")
	}
}

// TestTuningStoreFingerprintSeparation membuktikan item 7: hasil tuning
// hanya dapat dipakai ulang untuk fingerprint hardware/backend/compiler
// yang persis sama.
func TestTuningStoreFingerprintSeparation(t *testing.T) {
	store := NewTuningStore()
	cand := TuningCandidate{Name: "cand", Backend: compute.BackendReference, MaxWorkers: 1}
	pipeline := passPipelineFingerprint()
	key := TuningFingerprint("linux/amd64/p8", cand, CompilerVersion, pipeline)
	store.Put(key, TuningResult{Candidate: cand, Median: 42 * time.Microsecond, Samples: 5})
	if got, ok := store.Get(key); !ok || got.Median != 42*time.Microsecond {
		t.Fatalf("exact fingerprint lookup: %+v ok=%v", got, ok)
	}
	others := map[string]string{
		"different hardware":     TuningFingerprint("linux/arm64/p4", cand, CompilerVersion, pipeline),
		"different backend":      TuningFingerprint("linux/amd64/p8", TuningCandidate{Name: "cand", Backend: compute.BackendBLAS, MaxWorkers: 1}, CompilerVersion, pipeline),
		"different compiler":     TuningFingerprint("linux/amd64/p8", cand, CompilerVersion+1, pipeline),
		"different pipeline":     TuningFingerprint("linux/amd64/p8", cand, CompilerVersion, "other-pipeline"),
		"different worker count": TuningFingerprint("linux/amd64/p8", TuningCandidate{Name: "cand", Backend: compute.BackendReference, MaxWorkers: 4}, CompilerVersion, pipeline),
	}
	for name, other := range others {
		if _, ok := store.Get(other); ok {
			t.Errorf("%s must not reuse tuning result", name)
		}
	}
	hw := HardwareFingerprint()
	if !strings.HasPrefix(hw, runtime.GOOS+"/") {
		t.Fatalf("unexpected hardware fingerprint format: %s", hw)
	}
}
