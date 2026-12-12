package workflow

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

// ErrCheckpointNotFound dikembalikan store bila checkpoint run/tenant tidak ada.
var ErrCheckpointNotFound = errors.New("gotorch: workflow checkpoint not found")

// maxCheckpointBytes membatasi ukuran amplop checkpoint yang diterima
// UnmarshalCheckpoint sebelum JSON diurai. Digest SHA-256 dapat dihitung
// penyerang atas payload raksasa, jadi batas ukuran adalah kontrolnya.
const maxCheckpointBytes = 16 << 20

// Checkpoint adalah amplop state dengan digest integritas. Digest dihitung
// atas bytes JSON state mentah, sehingga perubahan isi apa pun terdeteksi
// saat decode.
type Checkpoint struct {
	SchemaVersion int       `json:"schema_version"`
	Digest        string    `json:"digest"`
	State         *RunState `json:"state"`
}

// Checkpoint membuat amplop checkpoint dari state ini.
func (s *RunState) Checkpoint() (*Checkpoint, error) {
	if err := s.Validate(); err != nil {
		return nil, err
	}
	raw, err := json.Marshal(s)
	if err != nil {
		return nil, fmt.Errorf("marshal run state: %w", err)
	}
	sum := sha256.Sum256(raw)
	return &Checkpoint{SchemaVersion: CheckpointSchemaVersion, Digest: hex.EncodeToString(sum[:]), State: CloneRunState(s)}, nil
}

// MarshalCheckpoint menserialisasi state sebagai checkpoint berdigest.
func (s *RunState) MarshalCheckpoint() ([]byte, error) {
	cp, err := s.Checkpoint()
	if err != nil {
		return nil, err
	}
	data, err := json.Marshal(cp)
	if err != nil {
		return nil, fmt.Errorf("marshal checkpoint: %w", err)
	}
	return data, nil
}

// UnmarshalCheckpoint mem-parsing dan memverifikasi checkpoint: versi skema
// harus didukung dan digest harus cocok dengan isi state mentah.
func UnmarshalCheckpoint(data []byte) (*RunState, error) {
	if int64(len(data)) > maxCheckpointBytes {
		return nil, fmt.Errorf("%w: checkpoint %d bytes exceeds limit %d", errs.ErrResourceExhausted, len(data), maxCheckpointBytes)
	}
	var wrapper struct {
		SchemaVersion int             `json:"schema_version"`
		Digest        string          `json:"digest"`
		State         json.RawMessage `json:"state"`
	}
	if err := json.Unmarshal(data, &wrapper); err != nil {
		return nil, fmt.Errorf("%w: checkpoint parse: %v", errs.ErrInvalidArgument, err)
	}
	if wrapper.SchemaVersion != CheckpointSchemaVersion {
		return nil, fmt.Errorf("%w: unsupported checkpoint schema version %d", errs.ErrUnsupportedSerializationVersion, wrapper.SchemaVersion)
	}
	if len(wrapper.State) == 0 {
		return nil, fmt.Errorf("%w: checkpoint state is empty", errs.ErrInvalidArgument)
	}
	sum := sha256.Sum256(wrapper.State)
	if wrapper.Digest != hex.EncodeToString(sum[:]) {
		return nil, fmt.Errorf("%w: checkpoint digest mismatch", errs.ErrInvalidState)
	}
	var state RunState
	if err := json.Unmarshal(wrapper.State, &state); err != nil {
		return nil, fmt.Errorf("%w: checkpoint state parse: %v", errs.ErrInvalidArgument, err)
	}
	if err := state.Validate(); err != nil {
		return nil, err
	}
	return &state, nil
}

// CheckpointStore menyimpan checkpoint per tenant+run. Implementasi wajib
// mengembalikan salinan yang bebas alias dari data yang disimpan.
type CheckpointStore interface {
	Save(ctx context.Context, cp *Checkpoint) error
	Load(ctx context.Context, tenantID, runID string) (*Checkpoint, error)
	Delete(ctx context.Context, tenantID, runID string) error
}

// MemoryCheckpointStore adalah store in-memory referensi. MaxHistory
// membatasi jumlah checkpoint historis yang ditahan per tenant+run;
// nilai <= 1 berarti hanya checkpoint terbaru yang disimpan.
type MemoryCheckpointStore struct {
	mu         sync.Mutex
	byKey      map[string][]*Checkpoint
	maxHistory int
}

// NewMemoryCheckpointStore membuat store in-memory dengan retensi historis.
func NewMemoryCheckpointStore(maxHistory int) *MemoryCheckpointStore {
	if maxHistory < 1 {
		maxHistory = 1
	}
	return &MemoryCheckpointStore{byKey: map[string][]*Checkpoint{}, maxHistory: maxHistory}
}

func checkpointKey(tenantID, runID string) string { return tenantID + "\x00" + runID }

func cloneCheckpoint(cp *Checkpoint) (*Checkpoint, error) {
	if cp == nil || cp.State == nil {
		return nil, fmt.Errorf("%w: nil checkpoint", errs.ErrInvalidArgument)
	}
	data, err := json.Marshal(cp)
	if err != nil {
		return nil, err
	}
	state, err := UnmarshalCheckpoint(data)
	if err != nil {
		return nil, err
	}
	return state.Checkpoint()
}

// Save menyimpan checkpoint (salinan defensif) dan memangkas histori
// berlebih untuk tenant+run yang sama.
func (s *MemoryCheckpointStore) Save(ctx context.Context, cp *Checkpoint) error {
	if s == nil {
		return errs.ErrInvalidArgument
	}
	if ctx == nil {
		return errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if cp == nil || cp.State == nil {
		return fmt.Errorf("%w: nil checkpoint", errs.ErrInvalidArgument)
	}
	if err := cp.State.Validate(); err != nil {
		return err
	}
	if err := enforceWorkflowTenant(ctx, cp.State.TenantID); err != nil {
		return err
	}
	stored, err := cloneCheckpoint(cp)
	if err != nil {
		return err
	}
	key := checkpointKey(cp.State.TenantID, cp.State.RunID)
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.byKey == nil {
		s.byKey = map[string][]*Checkpoint{}
	}
	history := append(s.byKey[key], stored)
	if len(history) > s.maxHistory {
		history = append([]*Checkpoint(nil), history[len(history)-s.maxHistory:]...)
	}
	s.byKey[key] = history
	return nil
}

// Load mengembalikan checkpoint terbaru untuk tenant+run, atau
// ErrCheckpointNotFound bila tidak ada (termasuk tenant yang salah).
func (s *MemoryCheckpointStore) Load(ctx context.Context, tenantID, runID string) (*Checkpoint, error) {
	if s == nil {
		return nil, errs.ErrInvalidArgument
	}
	if ctx == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := enforceWorkflowTenant(ctx, tenantID); err != nil {
		return nil, err
	}
	s.mu.Lock()
	history := s.byKey[checkpointKey(tenantID, runID)]
	var latest *Checkpoint
	if len(history) > 0 {
		latest = history[len(history)-1]
	}
	s.mu.Unlock()
	if latest == nil {
		return nil, fmt.Errorf("%w: tenant/run checkpoint not found", ErrCheckpointNotFound)
	}
	return cloneCheckpoint(latest)
}

// Delete menghapus semua histori checkpoint tenant+run. Menghapus yang
// tidak ada bukan error.
func (s *MemoryCheckpointStore) Delete(ctx context.Context, tenantID, runID string) error {
	if s == nil {
		return errs.ErrInvalidArgument
	}
	if ctx == nil {
		return errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := enforceWorkflowTenant(ctx, tenantID); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.byKey, checkpointKey(tenantID, runID))
	return nil
}

// DeleteTenant menghapus semua histori checkpoint satu tenant
// sebagai bagian offboarding tenant (T22.4) dan mengembalikan
// jumlah kunci tenant+run yang dihapus. Operasi destruktif ini
// menuntut principal tenant itu sendiri atau pemegang role admin.
func (s *MemoryCheckpointStore) DeleteTenant(ctx context.Context, tenant identity.TenantID) (int, error) {
	if s == nil {
		return 0, errs.ErrInvalidArgument
	}
	if ctx == nil {
		return 0, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if err := tenant.Validate(); err != nil {
		return 0, err
	}
	principal, err := identity.RequirePrincipal(ctx)
	if err != nil {
		return 0, err
	}
	if principal.TenantID != tenant && !principal.HasRole(identity.RoleAdmin) {
		return 0, fmt.Errorf("%w: tenant deletion requires the tenant principal or an admin", errs.ErrUnauthorized)
	}
	prefix := string(tenant) + "\x00"
	s.mu.Lock()
	defer s.mu.Unlock()
	removed := 0
	for key := range s.byKey {
		if strings.HasPrefix(key, prefix) {
			delete(s.byKey, key)
			removed++
		}
	}
	return removed, nil
}
