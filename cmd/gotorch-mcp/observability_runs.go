// Package main — observability_runs.go mengimplementasikan ringkasan run
// inferensi MCP TASK_47 T47.2: get_inference_run_summary. TASK_46 sengaja
// sinkron tanpa run registry; store di sini adalah retensi metadata-only
// yang sempit dan caller-scoped (desain audit T47.0 §5), bukan scheduler.
// Prompt, output, dan teks error tidak pernah disimpan; hanya metadata
// terbatasi dan kategori error tertutup TASK_21.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/observability"
)

// Batas keras store run adapter. Kapasitas efektif diturunkan dari
// RetentionConfig policy dan di-clamp ke rentang ini.
const (
	minRetainedRuns     = 1
	maxRetainedRuns     = 1024
	defaultRetainedRuns = 256
)

// runtimeRunRecord adalah satu ringkasan run metadata-only. Principal
// adalah pemilik internal untuk pemeriksaan akses dan tidak pernah
// diproyeksikan ke respons.
type runtimeRunRecord struct {
	RunID           string
	Principal       string
	Alias           string
	ModelName       string
	Revision        string
	Backend         string
	StartedAt       time.Time
	EndedAt         time.Time
	DurationMS      int64
	TokensGenerated *int
	MaxOutputTokens int
	FinishReason    string
	ErrorCategory   observability.ErrorCategory
}

// runtimeRunStore adalah retensi berbatas ringkasan run dalam satu proses.
// Store tidak pernah memegang tensor, model, atau handle berkas; restart
// proses menghilangkan seluruh isi (tidak ada persistensi yang diotorisasi).
type runtimeRunStore struct {
	mu       sync.Mutex
	capacity int
	ttl      time.Duration
	byID     map[string]*runtimeRunRecord
	order    []string
}

func newRuntimeRunStore(capacity int, ttl time.Duration) *runtimeRunStore {
	if capacity < minRetainedRuns {
		capacity = minRetainedRuns
	}
	if capacity > maxRetainedRuns {
		capacity = maxRetainedRuns
	}
	return &runtimeRunStore{
		capacity: capacity,
		ttl:      ttl,
		byID:     make(map[string]*runtimeRunRecord),
	}
}

// clampedRetention menurunkan kapasitas retensi dan TTL dari policy runtime
// existing dengan batas keras adapter.
func clampedRetention(policy *RuntimePolicy) (int, time.Duration) {
	capacity := defaultRetainedRuns
	ttl := DefaultRetentionTTL
	if policy != nil {
		retention := policy.Config().Retention
		if retention.MaxRetainedResults > 0 {
			capacity = retention.MaxRetainedResults
		}
		if retention.TTL > 0 {
			ttl = retention.TTL
		}
	}
	if capacity < minRetainedRuns {
		capacity = minRetainedRuns
	}
	if capacity > maxRetainedRuns {
		capacity = maxRetainedRuns
	}
	return capacity, ttl
}

func newRuntimeRunStoreForPolicy(policy *RuntimePolicy) *runtimeRunStore {
	capacity, ttl := clampedRetention(policy)
	return newRuntimeRunStore(capacity, ttl)
}

// sweepLocked membuang record kedaluwarsa (lazy, dipanggil saat insert dan
// lookup). Pemanggil wajib memegang mu.
func (s *runtimeRunStore) sweepLocked(now time.Time) {
	if s == nil || s.ttl <= 0 {
		return
	}
	kept := s.order[:0]
	for _, id := range s.order {
		record := s.byID[id]
		if record == nil {
			continue
		}
		if now.Sub(record.StartedAt) > s.ttl {
			delete(s.byID, id)
			continue
		}
		kept = append(kept, id)
	}
	s.order = kept
}

// insert menyimpan record dan mengembalikan ID-nya. Record tertua terbuang
// saat kapasitas tercapai (drop-oldest).
func (s *runtimeRunStore) insert(record *runtimeRunRecord) string {
	if s == nil || record == nil || record.RunID == "" {
		return ""
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.byID == nil {
		// Nilai nol store diinisialisasi malas (konstruktor adalah jalur
		// produksi; ini hanya menutup panic map nil pada pemakaian baru).
		s.byID = make(map[string]*runtimeRunRecord)
	}
	if s.capacity < minRetainedRuns {
		s.capacity = defaultRetainedRuns
	}
	if s.capacity > maxRetainedRuns {
		s.capacity = maxRetainedRuns
	}
	s.sweepLocked(time.Now())
	if _, exists := s.byID[record.RunID]; !exists {
		s.order = append(s.order, record.RunID)
	}
	s.byID[record.RunID] = record
	for len(s.order) > s.capacity {
		oldest := s.order[0]
		s.order = s.order[1:]
		delete(s.byID, oldest)
	}
	return record.RunID
}

// lookup mengembalikan salinan record hanya bila principal pemanggil adalah
// pemiliknya. Run tidak dikenal, kedaluwarsa, dan milik principal lain
// semuanya tidak dapat dibedakan oleh pemanggil (nil yang sama).
func (s *runtimeRunStore) lookup(principal, runID string) *runtimeRunRecord {
	if s == nil || principal == "" || runID == "" {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.sweepLocked(time.Now())
	record := s.byID[runID]
	if record == nil || record.Principal != principal {
		return nil
	}
	found := *record
	if record.TokensGenerated != nil {
		tokens := *record.TokensGenerated
		found.TokensGenerated = &tokens
	}
	return &found
}

// len melaporkan jumlah record tersimpan saat ini (pengujian internal).
func (s *runtimeRunStore) len() int {
	if s == nil {
		return 0
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.sweepLocked(time.Now())
	return len(s.byID)
}

// validRunID memeriksa format run ID TASK_21: 32 hex kecil dan bukan nol.
func validRunID(id string) bool {
	if len(id) != 32 {
		return false
	}
	allZero := true
	for i := 0; i < len(id); i++ {
		c := id[i]
		if !(c >= '0' && c <= '9' || c >= 'a' && c <= 'f') {
			return false
		}
		if c != '0' {
			allZero = false
		}
	}
	return !allZero
}

// inferenceRunFinish memetakan akhir panggilan inferensi ke finish_reason
// ringkasan dan kategori error tertutup TASK_21 dari sentinel penyebab.
func inferenceRunFinish(err error) (string, observability.ErrorCategory) {
	if err == nil {
		return "completed", observability.ErrorCategoryNone
	}
	switch {
	case errors.Is(err, context.DeadlineExceeded):
		return "timeout", observability.ErrorCategoryDeadlineExceeded
	case errors.Is(err, context.Canceled):
		return "cancelled", observability.ErrorCategoryCancelled
	default:
		return "error", observability.Classify(err)
	}
}

// recordInferenceRun menyimpan ringkasan satu panggilan inferensi yang
// sudah lolos admission dan mengembalikan run ID baru (kosong bila store
// tidak terikat atau pembuatan ID gagal — panggilan tetap berhasil).
func (s *Server) recordInferenceRun(principal string, entry ModelAlias, backend string, started time.Time, duration time.Duration, tokensGenerated *int, maxOutputTokens int, err error) string {
	if s == nil || s.runStore == nil || principal == "" {
		return ""
	}
	runID, idErr := observability.NewCorrelationID()
	if idErr != nil {
		return ""
	}
	finish, category := inferenceRunFinish(err)
	started = started.UTC()
	var tokensCopy *int
	if tokensGenerated != nil {
		value := *tokensGenerated
		tokensCopy = &value
	}
	record := &runtimeRunRecord{
		RunID:           runID,
		Principal:       principal,
		Alias:           entry.Alias,
		ModelName:       entry.ModelName,
		Revision:        entry.Revision,
		Backend:         backend,
		StartedAt:       started,
		EndedAt:         started.Add(duration),
		DurationMS:      duration.Milliseconds(),
		TokensGenerated: tokensCopy,
		MaxOutputTokens: maxOutputTokens,
		FinishReason:    finish,
	}
	if err != nil {
		record.ErrorCategory = category
	}
	return s.runStore.insert(record)
}

// inferenceRunSummaryProjection adalah proyeksi allowlist satu ringkasan run.
type inferenceRunSummaryProjection struct {
	RunID           string                      `json:"run_id"`
	Alias           string                      `json:"alias"`
	ModelName       string                      `json:"model_name"`
	Revision        string                      `json:"revision"`
	Backend         string                      `json:"backend"`
	StartedAt       time.Time                   `json:"started_at"`
	EndedAt         time.Time                   `json:"ended_at"`
	DurationMS      int64                       `json:"duration_ms"`
	TokensGenerated *int                        `json:"tokens_generated,omitempty"`
	MaxOutputTokens int                         `json:"max_output_tokens"`
	FinishReason    string                      `json:"finish_reason"`
	ErrorCategory   observability.ErrorCategory `json:"error_category,omitempty"`
}

type getInferenceRunSummaryArgs struct {
	RunID string `json:"run_id,omitempty"`
}

func (s *Server) callGetInferenceRunSummary(ctx context.Context, rawArgs json.RawMessage) map[string]any {
	var args getInferenceRunSummaryArgs
	if err := strictUnmarshal(rawArgs, &args); err != nil {
		return toolTextResult("invalid arguments: "+err.Error(), true)
	}
	if !s.runtimeAllowed(ctx, "get_inference_run_summary") {
		return runtimeDeniedResult()
	}
	if observabilityCtxCancelled(ctx) {
		return toolTextResult(runtimeRequestCancelled, true)
	}
	caller, _ := runtimeCallerFromContext(ctx)
	// Format salah, ID tak dikenal, kedaluwarsa, dan milik principal lain
	// semuanya menghasilkan denials generik yang identik (tanpa oracle).
	if !validRunID(args.RunID) || s.runStore == nil {
		return runtimeDeniedResult()
	}
	record := s.runStore.lookup(caller.Principal, args.RunID)
	if record == nil {
		return runtimeDeniedResult()
	}
	return runtimeJSONResult(inferenceRunSummaryProjection{
		RunID:           record.RunID,
		Alias:           record.Alias,
		ModelName:       record.ModelName,
		Revision:        record.Revision,
		Backend:         record.Backend,
		StartedAt:       record.StartedAt,
		EndedAt:         record.EndedAt,
		DurationMS:      record.DurationMS,
		TokensGenerated: record.TokensGenerated,
		MaxOutputTokens: record.MaxOutputTokens,
		FinishReason:    record.FinishReason,
		ErrorCategory:   record.ErrorCategory,
	})
}
