package fleet

import (
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// ProcessState adalah liveness proses worker: apakah prosesnya hidup
// dan terhubung sama sekali. Nilai ini tidak mengatakan apa-apa tentang
// kesiapan melayani.
type ProcessState string

const (
	ProcessUnknown ProcessState = "unknown"
	ProcessAlive   ProcessState = "alive"
	ProcessDead    ProcessState = "dead"
)

// Validate memeriksa process state adalah nilai tertutup.
func (s ProcessState) Validate() error {
	switch s {
	case ProcessUnknown, ProcessAlive, ProcessDead:
		return nil
	default:
		return fmt.Errorf("%w: unknown process state %q", errs.ErrInvalidArgument, s)
	}
}

// WorkerReadiness adalah kesiapan worker sebagai proses: apakah ia
// dapat menerima pekerjaan sama sekali, sebelum melihat model apa pun.
type WorkerReadiness string

const (
	ReadinessUnknown  WorkerReadiness = "unknown"
	ReadinessReady    WorkerReadiness = "ready"
	ReadinessNotReady WorkerReadiness = "not_ready"
)

// Validate memeriksa worker readiness adalah nilai tertutup.
func (s WorkerReadiness) Validate() error {
	switch s {
	case ReadinessUnknown, ReadinessReady, ReadinessNotReady:
		return nil
	default:
		return fmt.Errorf("%w: unknown worker readiness %q", errs.ErrInvalidArgument, s)
	}
}

// ModelReadinessState adalah state muat model pada satu worker untuk
// satu revisi. Nilai-nilainya sengaja sama dengan gateway.ModelState
// (loading/ready/draining/unloaded) agar adapter pemetaan di lapisan
// atas bersifat tekstual; paket ini tidak mengimpor gateway.
type ModelReadinessState string

const (
	ModelReadinessUnknown  ModelReadinessState = "unknown"
	ModelReadinessLoading  ModelReadinessState = "loading"
	ModelReadinessReady    ModelReadinessState = "ready"
	ModelReadinessDraining ModelReadinessState = "draining"
	ModelReadinessUnloaded ModelReadinessState = "unloaded"
)

// Validate memeriksa model readiness state adalah nilai tertutup.
func (s ModelReadinessState) Validate() error {
	switch s {
	case ModelReadinessUnknown, ModelReadinessLoading, ModelReadinessReady,
		ModelReadinessDraining, ModelReadinessUnloaded:
		return nil
	default:
		return fmt.Errorf("%w: unknown model readiness state %q", errs.ErrInvalidArgument, s)
	}
}

// ModelReadiness adalah kesiapan satu revisi model pada satu worker.
type ModelReadiness struct {
	ModelID  string              `json:"model_id"`
	Revision string              `json:"revision"`
	State    ModelReadinessState `json:"state"`
}

// ReadinessSnapshot adalah snapshot kesiapan satu instance yang
// memisahkan empat dimensi yang tidak boleh dicampur:
//
//   - Process: liveness proses (hidup/mati/tak diketahui);
//   - Worker: kesiapan worker menerima pekerjaan;
//   - Models: kesiapan tiap revisi model (loading/ready/draining/
//     unloaded), per model+revisi, bukan satu flag global;
//   - Draining: worker sedang dikuras dan tidak menerima pekerjaan
//     baru walau modelnya ready.
//
// Snapshot yang sehat dalam satu dimensi tidak menyembunyikan dimensi
// lain yang tidak sehat: EligibleFor menuntut semuanya sekaligus.
// Snapshot adalah laporan dari lapisan bawah (supervisor/gateway/
// runtime); fleet tidak menghasilkannya dari registrasi saja.
type ReadinessSnapshot struct {
	SchemaVersion int              `json:"schema_version"`
	ClusterID     string           `json:"cluster_id"`
	GroupID       string           `json:"group_id"`
	InstanceID    string           `json:"instance_id"`
	Process       ProcessState     `json:"process"`
	Worker        WorkerReadiness  `json:"worker"`
	Models        []ModelReadiness `json:"models,omitempty"`
	Draining      bool             `json:"draining"`
	ObservedAt    time.Time        `json:"observed_at"`
}

const maxModelReadinessEntries = 64

// Validate memeriksa invarian snapshot: identitas lengkap, dimensi
// tertutup, entri model terbatas dan unik per (model, revisi), waktu
// observasi terisi (tanpa itu kesegaran tidak dapat dinilai).
func (s ReadinessSnapshot) Validate() error {
	if s.SchemaVersion != SchemaVersion {
		return fmt.Errorf("%w: unsupported readiness schema version %d", errs.ErrUnsupportedSerializationVersion, s.SchemaVersion)
	}
	if !validID(s.ClusterID) {
		return fmt.Errorf("%w: invalid cluster id %q", errs.ErrInvalidArgument, s.ClusterID)
	}
	if !validID(s.GroupID) {
		return fmt.Errorf("%w: invalid group id %q", errs.ErrInvalidArgument, s.GroupID)
	}
	if !validID(s.InstanceID) {
		return fmt.Errorf("%w: invalid instance id %q", errs.ErrInvalidArgument, s.InstanceID)
	}
	if err := s.Process.Validate(); err != nil {
		return err
	}
	if err := s.Worker.Validate(); err != nil {
		return err
	}
	if len(s.Models) > maxModelReadinessEntries {
		return fmt.Errorf("%w: model readiness entries %d exceeds limit %d", errs.ErrInvalidArgument, len(s.Models), maxModelReadinessEntries)
	}
	seen := make(map[string]struct{}, len(s.Models))
	for _, m := range s.Models {
		if !validID(m.ModelID) {
			return fmt.Errorf("%w: invalid model id %q", errs.ErrInvalidArgument, m.ModelID)
		}
		if !validRevisionToken(m.Revision) {
			return fmt.Errorf("%w: invalid model revision %q", errs.ErrInvalidArgument, m.Revision)
		}
		if err := m.State.Validate(); err != nil {
			return err
		}
		key := m.ModelID + "/" + m.Revision
		if _, dup := seen[key]; dup {
			return fmt.Errorf("%w: duplicate model readiness %q", errs.ErrInvalidArgument, key)
		}
		seen[key] = struct{}{}
	}
	if s.ObservedAt.IsZero() {
		return fmt.Errorf("%w: readiness observed_at must be set", errs.ErrInvalidArgument)
	}
	return nil
}

// ModelState mengembalikan state kesiapan satu revisi model, atau
// false bila revisi itu tidak ada dalam snapshot.
func (s ReadinessSnapshot) ModelState(modelID, revision string) (ModelReadinessState, bool) {
	for _, m := range s.Models {
		if m.ModelID == modelID && m.Revision == revision {
			return m.State, true
		}
	}
	return "", false
}

// EligibleFor melaporkan apakah snapshot mengizinkan pekerjaan baru
// untuk revisi model tersebut, beserta kode alasan bila tidak. Kode
// memakai himpunan Reason* pada capability.go. True hanya bila proses
// alive, worker ready, model ready pada revisi itu, dan tidak sedang
// draining.
func (s ReadinessSnapshot) EligibleFor(modelID, revision string) (bool, []string) {
	var reasons []string
	if s.Process != ProcessAlive {
		reasons = append(reasons, ReasonProcessNotAlive)
	}
	if s.Worker != ReadinessReady {
		reasons = append(reasons, ReasonWorkerNotReady)
	}
	if s.Draining {
		reasons = append(reasons, ReasonDraining)
	}
	state, ok := s.ModelState(modelID, revision)
	if !ok || state != ModelReadinessReady {
		reasons = append(reasons, ReasonModelNotReady)
	}
	return len(reasons) == 0, reasons
}

func cloneReadiness(s ReadinessSnapshot) ReadinessSnapshot {
	out := s
	if s.Models != nil {
		out.Models = append([]ModelReadiness(nil), s.Models...)
	}
	return out
}
