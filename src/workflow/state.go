package workflow

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// CheckpointSchemaVersion adalah versi skema RunState yang ditulis engine.
const CheckpointSchemaVersion = 1

// NodeRecordStatus adalah status penyelesaian satu node dalam RunState.
type NodeRecordStatus string

const (
	NodeRecordCompleted NodeRecordStatus = "completed"
	NodeRecordSkipped   NodeRecordStatus = "skipped"
)

// NodeRecord mencatat hasil satu node yang sudah selesai pada checkpoint.
// Output disimpan sebagai JSON mentah agar checkpoint dapat diserialisasi
// dan diverifikasi digestnya; nilai ini di-decode kembali menjadi nilai
// generik JSON (map/slice/string/bool/float64) saat resume.
type NodeRecord struct {
	Status     NodeRecordStatus `json:"status"`
	Output     json.RawMessage  `json:"output,omitempty"`
	Step       int64            `json:"step"`
	Iterations int              `json:"iterations,omitempty"`
}

// EffectRecord mencatat satu efek berside-effect yang sudah commit.
type EffectRecord struct {
	Key       string `json:"key"`
	NodeID    string `json:"node_id"`
	Iteration int    `json:"iteration"`
}

// RunState adalah state workflow yang dapat di-checkpoint dan di-resume.
//
// RunState sengaja terpisah dari: prompt history (engine tidak pernah
// menyimpan input workflow — caller memasok ulang input saat resume),
// retrieved context (domain paket rag, bukan state engine), trace run
// (observability sesaat di Run, bukan state), dan long-term application
// memory (milik aplikasi). Isinya hanya kontrol alur: node mana yang sudah
// selesai beserta output JSON-nya, counter budget kumulatif, dan efek
// idempotency yang sudah commit.
type RunState struct {
	SchemaVersion     int                   `json:"schema_version"`
	RunID             string                `json:"run_id"`
	TenantID          string                `json:"tenant_id,omitempty"`
	DefinitionName    string                `json:"definition_name"`
	DefinitionVersion string                `json:"definition_version"`
	Status            RunStatus             `json:"status"`
	Records           map[string]NodeRecord `json:"records"`
	CommittedEffects  []EffectRecord        `json:"committed_effects,omitempty"`
	StepsExecuted     int64                 `json:"steps_executed"`
	ModelCalls        int64                 `json:"model_calls"`
	TokensUsed        int64                 `json:"tokens_used"`
	OutputBytes       int64                 `json:"output_bytes"`
	OutputsRedacted   bool                  `json:"outputs_redacted,omitempty"`
}

// CloneRunState membuat salinan dalam state (records dan effects disalin).
func CloneRunState(s *RunState) *RunState {
	if s == nil {
		return nil
	}
	out := *s
	if s.Records != nil {
		out.Records = make(map[string]NodeRecord, len(s.Records))
		for k, v := range s.Records {
			v.Output = append(json.RawMessage(nil), v.Output...)
			out.Records[k] = v
		}
	}
	out.CommittedEffects = append([]EffectRecord(nil), s.CommittedEffects...)
	return &out
}

// Validate memeriksa invarian dasar state: skema didukung, identitas ada,
// status dikenal, dan counter tidak negatif.
func (s *RunState) Validate() error {
	if s == nil {
		return fmt.Errorf("%w: nil run state", errs.ErrInvalidArgument)
	}
	if s.SchemaVersion != CheckpointSchemaVersion {
		return fmt.Errorf("%w: unsupported checkpoint schema version %d", errs.ErrUnsupportedSerializationVersion, s.SchemaVersion)
	}
	if !nonEmptyTrimmed(s.RunID) {
		return fmt.Errorf("%w: run state id is required", errs.ErrInvalidArgument)
	}
	if !nonEmptyTrimmed(s.DefinitionName) || !nonEmptyTrimmed(s.DefinitionVersion) {
		return fmt.Errorf("%w: run state definition identity is required", errs.ErrInvalidArgument)
	}
	switch s.Status {
	case RunPending, RunRunning, RunPaused, RunCompleted, RunFailed, RunCancelled:
	default:
		return fmt.Errorf("%w: unknown run state status %q", errs.ErrInvalidArgument, s.Status)
	}
	if s.StepsExecuted < 0 || s.ModelCalls < 0 || s.TokensUsed < 0 || s.OutputBytes < 0 {
		return fmt.Errorf("%w: run state counters must be non-negative", errs.ErrInvalidArgument)
	}
	for id, rec := range s.Records {
		if rec.Status != NodeRecordCompleted && rec.Status != NodeRecordSkipped {
			return fmt.Errorf("%w: node %q record status %q invalid", errs.ErrInvalidArgument, id, rec.Status)
		}
		if rec.Step < 0 || rec.Iterations < 0 {
			return fmt.Errorf("%w: node %q record counters must be non-negative", errs.ErrInvalidArgument, id)
		}
	}
	return nil
}

// Resumable melaporkan apakah state dapat dilanjutkan dengan Resume.
// State paused dan running (terinterupsi) dapat di-resume; state terminal
// (completed/failed/cancelled) dan state teredaksi tidak dapat.
func (s *RunState) Resumable() bool {
	if s == nil || s.OutputsRedacted {
		return false
	}
	return s.Status == RunPaused || s.Status == RunRunning || s.Status == RunPending
}

// Transition memvalidasi transisi status bertipe dan menerapkannya.
// Transisi keluar dari status terminal (completed/failed/cancelled) selalu
// ditolak.
func (s *RunState) Transition(to RunStatus) error {
	if s == nil {
		return fmt.Errorf("%w: nil run state", errs.ErrInvalidArgument)
	}
	if !validTransition(s.Status, to) {
		return fmt.Errorf("%w: run state transition %q -> %q not allowed", errs.ErrInvalidState, s.Status, to)
	}
	s.Status = to
	return nil
}

func validTransition(from, to RunStatus) bool {
	switch from {
	case RunPending:
		return to == RunRunning || to == RunCancelled
	case RunRunning:
		return to == RunPaused || to == RunCompleted || to == RunFailed || to == RunCancelled
	case RunPaused:
		return to == RunRunning || to == RunCancelled || to == RunFailed
	default:
		return false
	}
}

// Redacted mengembalikan salinan yang aman dibagikan untuk debugging/audit:
// output node dan kunci efek dibersihkan. Salinan teredaksi tidak dapat
// di-resume (Resume akan menolaknya) karena input hilir telah hilang.
func (s *RunState) Redacted() *RunState {
	if s == nil {
		return nil
	}
	out := CloneRunState(s)
	for id, rec := range out.Records {
		rec.Output = nil
		out.Records[id] = rec
	}
	for i := range out.CommittedEffects {
		out.CommittedEffects[i].Key = ""
	}
	out.OutputsRedacted = true
	return out
}

// EffectRegistry mencatat kunci efek berside-effect yang sudah commit.
// Registry dapat dipulihkan dari EffectRecord pada checkpoint sehingga
// resume tidak mengulang efek yang sama.
type EffectRegistry struct {
	mu        sync.Mutex
	committed map[string]bool
}

// NewEffectRegistry membuat registry efek kosong.
func NewEffectRegistry() *EffectRegistry {
	return &EffectRegistry{committed: map[string]bool{}}
}

// Has melaporkan apakah key sudah pernah commit.
func (r *EffectRegistry) Has(key string) bool {
	if r == nil || strings.TrimSpace(key) == "" {
		return false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.committed[key]
}

// Commit menandai key sebagai sudah commit. Mengembalikan true bila key
// baru dicatat pada panggilan ini.
func (r *EffectRegistry) Commit(key string) bool {
	if r == nil || strings.TrimSpace(key) == "" {
		return false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.committed == nil {
		r.committed = map[string]bool{}
	}
	if r.committed[key] {
		return false
	}
	r.committed[key] = true
	return true
}

// Restore menandai semua key dari record checkpoint sebagai sudah commit.
func (r *EffectRegistry) Restore(records []EffectRecord) {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.committed == nil {
		r.committed = map[string]bool{}
	}
	for _, rec := range records {
		if rec.Key != "" {
			r.committed[rec.Key] = true
		}
	}
}

// Do menjalankan fn hanya bila key belum commit; setelah fn sukses key
// dicatat atomik. Bila key sudah commit, fn tidak dijalankan dan
// executed=false dikembalikan.
func (r *EffectRegistry) Do(ctx context.Context, key string, fn func() error) (executed bool, err error) {
	if r == nil {
		return false, errs.ErrInvalidArgument
	}
	if ctx == nil {
		return false, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return false, err
	}
	if strings.TrimSpace(key) == "" {
		return false, fmt.Errorf("%w: effect key is required", errs.ErrInvalidArgument)
	}
	if fn == nil {
		return false, fmt.Errorf("%w: effect function is nil", errs.ErrInvalidArgument)
	}
	if r.Has(key) {
		return false, nil
	}
	if err := fn(); err != nil {
		return false, err
	}
	r.Commit(key)
	return true, nil
}
