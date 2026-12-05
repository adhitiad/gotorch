package compiler

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/errs"
)

// Batas atas pencarian autotuning agar tidak pernah menjadi pencarian tak
// terbatas saat startup.
const (
	maxTuningCandidates      = 16
	maxTuningWarmup          = 10
	maxTuningRepetitions     = 25
	defaultTuningWarmup      = 1
	defaultTuningRepetitions = 5
)

// TuningCandidate adalah satu konfigurasi eksekusi yang dapat dicoba
// autotuner: preferensi backend terpilih dan batas worker plan.
type TuningCandidate struct {
	Name       string
	Backend    compute.BackendKind
	MaxWorkers int
}

// DefaultTuningCandidate adalah pilihan deterministik yang selalu dipakai
// bila autotuning dinonaktifkan atau tidak ada kandidat terukur.
func DefaultTuningCandidate() TuningCandidate {
	return TuningCandidate{Name: "default", Backend: compute.BackendReference, MaxWorkers: 1}
}

// TuningResult adalah hasil pengukuran satu kandidat.
type TuningResult struct {
	Candidate TuningCandidate
	Median    time.Duration
	Samples   int
}

// Autotuner mengevaluasi kandidat terbatas dengan warm-up dan pengukuran
// berulang, memilih median tercepat. Zero value berarti nonaktif:
// Tune mengembalikan kandidat default deterministik tanpa memanggil fn.
type Autotuner struct {
	Enabled     bool
	Warmup      int
	Repetitions int
	Candidates  []TuningCandidate
}

// DefaultAutotuner mengembalikan autotuner aktif dengan batas konservatif.
func DefaultAutotuner() *Autotuner {
	return &Autotuner{
		Enabled:     true,
		Warmup:      defaultTuningWarmup,
		Repetitions: defaultTuningRepetitions,
	}
}

func (a *Autotuner) defaultCandidate() TuningCandidate {
	if a != nil && len(a.Candidates) > 0 {
		return a.Candidates[0]
	}
	return DefaultTuningCandidate()
}

// Tune menjalankan fn untuk warm-up dan pengukuran tiap kandidat lalu
// mengembalikan kandidat dengan median durasi terkecil (tie-break: kandidat
// paling awal). Kandidat yang error selama warm-up atau pengukuran
// didiskualifikasi; bila semua gagal, error terakhir dikembalikan bersama
// kandidat default.
func (a *Autotuner) Tune(fn func(TuningCandidate) (time.Duration, error)) (TuningCandidate, error) {
	if a == nil || !a.Enabled {
		return a.defaultCandidate(), nil
	}
	if fn == nil {
		return a.defaultCandidate(), fmt.Errorf("%w: nil tuning measurement function", errs.ErrInvalidArgument)
	}
	if len(a.Candidates) == 0 {
		return DefaultTuningCandidate(), fmt.Errorf("%w: autotuner has no candidates", errs.ErrInvalidArgument)
	}
	if len(a.Candidates) > maxTuningCandidates {
		return a.defaultCandidate(), fmt.Errorf("%w: %d tuning candidates exceed limit %d", errs.ErrInvalidArgument, len(a.Candidates), maxTuningCandidates)
	}
	warmup := a.Warmup
	if warmup < 0 {
		warmup = 0
	}
	if warmup > maxTuningWarmup {
		warmup = maxTuningWarmup
	}
	reps := a.Repetitions
	if reps < 1 {
		reps = 1
	}
	if reps > maxTuningRepetitions {
		reps = maxTuningRepetitions
	}

	var best TuningCandidate
	var bestMedian time.Duration
	found := false
	var lastErr error
	for _, candidate := range a.Candidates {
		samples := make([]time.Duration, 0, reps)
		valid := true
		for i := 0; i < warmup; i++ {
			if _, err := fn(candidate); err != nil {
				lastErr = err
				valid = false
				break
			}
		}
		if !valid {
			continue
		}
		for i := 0; i < reps; i++ {
			d, err := fn(candidate)
			if err != nil {
				lastErr = err
				valid = false
				break
			}
			if d < 0 {
				lastErr = fmt.Errorf("%w: tuning measurement for candidate %q returned negative duration %v", errs.ErrInvalidArgument, candidate.Name, d)
				valid = false
				break
			}
			samples = append(samples, d)
		}
		if !valid || len(samples) == 0 {
			continue
		}
		median := medianDuration(samples)
		if !found || median < bestMedian {
			best = candidate
			bestMedian = median
			found = true
		}
	}
	if !found {
		if lastErr != nil {
			return a.defaultCandidate(), fmt.Errorf("%w: all tuning candidates failed: %v", errs.ErrInvalidArgument, lastErr)
		}
		return a.defaultCandidate(), fmt.Errorf("%w: no tuning candidate produced measurements", errs.ErrInvalidArgument)
	}
	return best, nil
}

func medianDuration(durations []time.Duration) time.Duration {
	sorted := append([]time.Duration(nil), durations...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i] < sorted[j] })
	n := len(sorted)
	if n == 0 {
		return 0
	}
	if n%2 == 1 {
		return sorted[n/2]
	}
	return (sorted[n/2-1] + sorted[n/2]) / 2
}

// HardwareFingerprint mengidentifikasi kelas hardware secara portabel dari
// GOOS/GOARCH dan jumlah prosesor logis. Pemanggil dengan informasi CPU
// yang lebih kaya boleh mengonstruksi ID-nya sendiri untuk TuningFingerprint.
func HardwareFingerprint() string {
	return fmt.Sprintf("%s/%s/p%d", runtime.GOOS, runtime.GOARCH, runtime.GOMAXPROCS(0))
}

// TuningFingerprint adalah kunci penyimpanan hasil tuning: hasil hanya
// boleh dipakai ulang untuk hardware, kandidat backend, versi compiler,
// dan fingerprint pipeline yang persis sama.
func TuningFingerprint(hardwareID string, candidate TuningCandidate, compilerVersion int, pipelineFingerprint string) string {
	parts := []string{
		hardwareID,
		candidate.Name,
		fmt.Sprintf("%d", int(candidate.Backend)),
		fmt.Sprintf("%d", candidate.MaxWorkers),
		fmt.Sprintf("%d", compilerVersion),
		pipelineFingerprint,
	}
	sum := sha256.Sum256([]byte(strings.Join(parts, "|")))
	return hex.EncodeToString(sum[:])
}

// defaultTuningStoreMaxEntries adalah batas entri bawaan TuningStore agar
// penyimpanan hasil tuning tidak tumbuh tanpa batas pada proses yang hidup
// lama. Entri tertua (urutan penyisipan terkecil) dievikt secara deterministik.
const defaultTuningStoreMaxEntries = 1024

type tuningStoreEntry struct {
	result TuningResult
	seq    int64
}

// TuningStore menyimpan hasil tuning berdasarkan fingerprint penuhnya.
// Lookup eksak saja: tidak pernah ada reuse lintas hardware/backend/compiler.
// Store terbatas: bila penuh, entri dengan urutan penyisipan terkecil
// dievikt sebelum entri baru disimpan (deterministik, bukan urutan map).
type TuningStore struct {
	mu         sync.RWMutex
	results    map[string]tuningStoreEntry
	maxEntries int
	nextSeq    int64
}

// NewTuningStore membuat store tuning kosong dengan batas bawaan
// defaultTuningStoreMaxEntries entri.
func NewTuningStore() *TuningStore {
	return NewTuningStoreWithLimit(defaultTuningStoreMaxEntries)
}

// NewTuningStoreWithLimit membuat store dengan batas entri eksplisit.
// Nilai maxEntries di bawah 1 memakai batas bawaan.
func NewTuningStoreWithLimit(maxEntries int) *TuningStore {
	if maxEntries < 1 {
		maxEntries = defaultTuningStoreMaxEntries
	}
	return &TuningStore{
		results:    make(map[string]tuningStoreEntry),
		maxEntries: maxEntries,
	}
}

// Len mengembalikan jumlah entri yang tersimpan saat ini.
func (s *TuningStore) Len() int {
	if s == nil {
		return 0
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.results)
}

// Put menyimpan hasil di bawah fingerprint yang diberikan, mengevikt entri
// tertua bila store sudah penuh.
func (s *TuningStore) Put(key string, result TuningResult) {
	if s == nil || key == "" {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.results == nil {
		s.results = make(map[string]tuningStoreEntry)
	}
	if s.maxEntries < 1 {
		s.maxEntries = defaultTuningStoreMaxEntries
	}
	if _, exists := s.results[key]; !exists {
		for len(s.results) >= s.maxEntries {
			s.evictOldestLocked()
		}
	}
	s.results[key] = tuningStoreEntry{result: result, seq: s.nextSeq}
	s.nextSeq++
}

// evictOldestLocked membuang entri dengan urutan penyisipan terkecil.
// Pemanggil harus memegang lock tulis.
func (s *TuningStore) evictOldestLocked() {
	var oldestKey string
	var oldestSeq int64
	first := true
	for key, entry := range s.results {
		if first || entry.seq < oldestSeq {
			first = false
			oldestKey = key
			oldestSeq = entry.seq
		}
	}
	if !first {
		delete(s.results, oldestKey)
	}
}

// Get mengembalikan hasil hanya untuk fingerprint yang persis cocok.
func (s *TuningStore) Get(key string) (TuningResult, bool) {
	if s == nil || key == "" {
		return TuningResult{}, false
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	entry, ok := s.results[key]
	if !ok {
		return TuningResult{}, false
	}
	return entry.result, true
}
