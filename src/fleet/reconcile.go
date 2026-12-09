package fleet

import (
	"fmt"
	"sort"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// Batas atas kebijakan rekonsiliasi. Deadline dan backoff dibatasi agar
// satu aksi kontrol tidak dapat menggantung tanpa batas dan retry tidak
// pernah menjadi tak terbatas.
const (
	maxActionDeadline = 30 * time.Minute
	maxBackoffLimit   = time.Hour
)

// ReconcilePolicy adalah kebijakan rekonsiliasi yang dinyatakan eksplisit
// oleh pemilik control plane. OwnerID adalah identitas controller yang
// memegang kepemilikan rekonsiliasi; aksi yang dihasilkannya selalu
// membawa owner ini dan generation desired sebagai fencing.
//
// Paket ini TIDAK menjalankan loop rekonsiliasi: Plan adalah fungsi murni
// dari (desired, observed, policy). Menjalankan aksi, memasang timer, dan
// memutuskan kapan Plan dipanggil ulang adalah pekerjaan executor di
// lapisan atas, yang wajib menghormati deadline dan konteks pemanggil.
type ReconcilePolicy struct {
	OwnerID        string
	MaxAttempts    uint32
	BaseBackoff    time.Duration
	MaxBackoff     time.Duration
	ActionDeadline time.Duration
}

// DefaultReconcilePolicy mengembalikan kebijakan awal yang wajar untuk
// owner yang diberikan. Nilai dapat diubah pemanggil dalam batas Validate.
func DefaultReconcilePolicy(ownerID string) ReconcilePolicy {
	return ReconcilePolicy{
		OwnerID:        ownerID,
		MaxAttempts:    5,
		BaseBackoff:    time.Second,
		MaxBackoff:     30 * time.Second,
		ActionDeadline: 2 * time.Minute,
	}
}

// Validate memeriksa kebijakan berada dalam batas yang diizinkan.
func (p ReconcilePolicy) Validate() error {
	if !validID(p.OwnerID) {
		return fmt.Errorf("%w: invalid reconcile owner id %q", errs.ErrInvalidArgument, p.OwnerID)
	}
	if p.MaxAttempts < 1 || p.MaxAttempts > maxReconcileAttempts {
		return fmt.Errorf("%w: max attempts %d outside [1,%d]", errs.ErrInvalidArgument, p.MaxAttempts, maxReconcileAttempts)
	}
	if p.BaseBackoff <= 0 {
		return fmt.Errorf("%w: base backoff must be positive", errs.ErrInvalidArgument)
	}
	if p.MaxBackoff < p.BaseBackoff {
		return fmt.Errorf("%w: max backoff %v is below base backoff %v", errs.ErrInvalidArgument, p.MaxBackoff, p.BaseBackoff)
	}
	if p.MaxBackoff > maxBackoffLimit {
		return fmt.Errorf("%w: max backoff %v exceeds limit %v", errs.ErrInvalidArgument, p.MaxBackoff, maxBackoffLimit)
	}
	if p.ActionDeadline <= 0 {
		return fmt.Errorf("%w: action deadline must be positive", errs.ErrInvalidArgument)
	}
	if p.ActionDeadline > maxActionDeadline {
		return fmt.Errorf("%w: action deadline %v exceeds limit %v", errs.ErrInvalidArgument, p.ActionDeadline, maxActionDeadline)
	}
	return nil
}

// BackoffForAttempt mengembalikan jeda sebelum percobaan berikut untuk
// attempt ke-n (mulai 1): BaseBackoff dikali dua per kenaikan, dibatasi
// MaxBackoff. Deterministik dan bebas overflow: nilai tidak pernah
// melampaui MaxBackoff dan attempt di luar [1, MaxAttempts] ditolak.
func (p ReconcilePolicy) BackoffForAttempt(attempt uint32) (time.Duration, error) {
	if err := p.Validate(); err != nil {
		return 0, err
	}
	if attempt < 1 || attempt > p.MaxAttempts {
		return 0, fmt.Errorf("%w: attempt %d outside [1,%d]", errs.ErrInvalidArgument, attempt, p.MaxAttempts)
	}
	return exponentialBackoff(p.BaseBackoff, p.MaxBackoff, attempt), nil
}

// exponentialBackoff menghitung jeda attempt ke-n (mulai 1): base
// dikali dua per kenaikan, dibatasi maksimum, bebas overflow.
func exponentialBackoff(base, maxBackoff time.Duration, attempt uint32) time.Duration {
	backoff := base
	if backoff > maxBackoff {
		return maxBackoff
	}
	for i := uint32(1); i < attempt; i++ {
		if backoff >= maxBackoff/2 {
			return maxBackoff
		}
		backoff *= 2
	}
	return backoff
}

// ActionKind adalah jenis aksi typed yang dihasilkan Plan. Tidak ada
// jenis aksi "shell" atau perintah bebas: executor lapisan atas hanya
// boleh menjalankan aksi-aksi ini.
type ActionKind string

const (
	// ActionCreateInstance meminta pembuatan instance baru. InstanceID
	// kosong karena identitas final diterbitkan saat enrollment; ordinal
	// pada IdempotencyKey membedakan aksi create dalam satu rencana.
	ActionCreateInstance ActionKind = "create_instance"
	// ActionUpdateInstance meminta instance menerapkan DesiredRevision
	// pada DesiredGeneration.
	ActionUpdateInstance ActionKind = "update_instance"
	// ActionHoldInstance menandai drift yang sengaja TIDAK disentuh:
	// instance draining/quarantined/failed dengan revisi tak sesuai
	// dibiarkan sampai lifecycle-nya berubah, bukan diperbarui paksa.
	ActionHoldInstance ActionKind = "hold_instance"
	// ActionRetireInstance meminta instance dihentikan dan dilepas.
	ActionRetireInstance ActionKind = "retire_instance"
)

func actionKindRank(k ActionKind) int {
	switch k {
	case ActionCreateInstance:
		return 0
	case ActionUpdateInstance:
		return 1
	case ActionHoldInstance:
		return 2
	case ActionRetireInstance:
		return 3
	default:
		return 4
	}
}

// retirePriority menentukan instance mana yang pensiun lebih dulu saat
// jumlah instance melebihi replicas: state terburuk pensiun lebih dulu,
// lalu urutan InstanceID agar pilihan deterministik.
func retirePriority(s LifecycleState) int {
	switch s {
	case LifecycleFailed:
		return 4
	case LifecycleQuarantined:
		return 3
	case LifecycleDraining:
		return 2
	case LifecyclePending:
		return 1
	default: // active
		return 0
	}
}

// Action adalah satu langkah rekonsiliasi yang harus dijalankan executor.
// IdempotencyKey stabil untuk (cluster, generation, group, kind, target):
// menjalankan ulang aksi yang sama aman dan executor dapat deduplikasi
// berdasarkan kunci ini. Deadline dan MaxAttempts disalin dari policy
// agar executor tidak perlu menafsirkan ulang kebijakan.
type Action struct {
	Kind              ActionKind    `json:"kind"`
	ClusterID         string        `json:"cluster_id"`
	GroupID           string        `json:"group_id"`
	InstanceID        string        `json:"instance_id,omitempty"`
	DesiredGeneration uint64        `json:"desired_generation"`
	DesiredRevision   Revision      `json:"desired_revision"`
	OwnerID           string        `json:"owner_id"`
	IdempotencyKey    string        `json:"idempotency_key"`
	Deadline          time.Duration `json:"deadline"`
	MaxAttempts       uint32        `json:"max_attempts"`
}

func actionKey(clusterID string, generation uint64, groupID string, kind ActionKind, target string) string {
	return fmt.Sprintf("%s/%d/%s/%s/%s", clusterID, generation, groupID, string(kind), target)
}

// Plan menghitung aksi rekonsiliasi dari selisih desired dan observed.
// Fungsi ini murni dan deterministik: urutan input observed tidak
// memengaruhi hasil.
//
// Aturan (per group yang diinginkan):
//   - instance retired tidak dihitung sebagai slot; kekurangan slot
//     menghasilkan create_instance per kekosongan.
//   - kelebihan slot pensiun mulai dari state failed, quarantined,
//     draining, pending, lalu active (urutan InstanceID dalam satu state).
//   - instance aktif/pending dengan generation diakui != desired atau
//     revisi != desired menghasilkan update_instance.
//   - instance draining/quarantined/failed dengan drift menghasilkan
//     hold_instance (tidak disentuh).
//   - instance yang selaras menghasilkan tanpa aksi.
//
// Group yang tidak lagi diinginkan: semua instance non-retired-nya
// dipensiunkan. Hasil nil berarti konvergen (tidak ada aksi). Batas
// ukuran input dan jumlah aksi hasil sama-sama ditegakkan; melebihi
// batas menghasilkan errs.ErrResourceExhausted, bukan rencana parsial.
func Plan(desired DesiredState, observed []ObservedState, policy ReconcilePolicy) ([]Action, error) {
	if err := policy.Validate(); err != nil {
		return nil, err
	}
	if err := desired.Validate(); err != nil {
		return nil, err
	}
	if len(observed) > maxObservedInPlan {
		return nil, fmt.Errorf("%w: observed states %d exceeds limit %d", errs.ErrResourceExhausted, len(observed), maxObservedInPlan)
	}
	desired = desired.normalized()

	byGroup := make(map[string][]ObservedState)
	seenInstances := make(map[string]struct{}, len(observed))
	for _, obs := range observed {
		obs = obs.normalized()
		if err := obs.Validate(); err != nil {
			return nil, err
		}
		if obs.ClusterID != desired.ClusterID {
			return nil, fmt.Errorf("%w: observed cluster %q does not match desired cluster %q", ErrClusterMismatch, obs.ClusterID, desired.ClusterID)
		}
		key := obs.GroupID + "/" + obs.InstanceID
		if _, dup := seenInstances[key]; dup {
			return nil, fmt.Errorf("%w: duplicate observed instance %q", errs.ErrInvalidArgument, key)
		}
		seenInstances[key] = struct{}{}
		byGroup[obs.GroupID] = append(byGroup[obs.GroupID], obs)
	}
	for groupID := range byGroup {
		group := byGroup[groupID]
		sort.Slice(group, func(i, j int) bool { return group[i].InstanceID < group[j].InstanceID })
		byGroup[groupID] = group
	}

	desiredGroups := make(map[string]DesiredGroup, len(desired.Groups))
	for _, g := range desired.Groups {
		desiredGroups[g.GroupID] = g
	}

	var actions []Action
	appendAction := func(a Action) error {
		actions = append(actions, a)
		if len(actions) > maxPlanActions {
			return fmt.Errorf("%w: plan actions exceed limit %d", errs.ErrResourceExhausted, maxPlanActions)
		}
		return nil
	}
	base := func(kind ActionKind, groupID, instanceID string, gen uint64, rev Revision) Action {
		return Action{
			Kind: kind, ClusterID: desired.ClusterID, GroupID: groupID, InstanceID: instanceID,
			DesiredGeneration: gen, DesiredRevision: cloneRevision(rev),
			OwnerID: policy.OwnerID, Deadline: policy.ActionDeadline, MaxAttempts: policy.MaxAttempts,
		}
	}

	// Group yang diinginkan: ciptakan kekurangan, pensiunkan kelebihan,
	// perbarui atau tahan yang drift.
	for _, group := range desired.Groups {
		live := make([]ObservedState, 0)
		for _, obs := range byGroup[group.GroupID] {
			if obs.Lifecycle != LifecycleRetired {
				live = append(live, obs)
			}
		}
		excess := 0
		if uint32(len(live)) > group.Replicas {
			excess = int(uint32(len(live)) - group.Replicas)
		}
		retiring := make(map[string]struct{}, excess)
		if excess > 0 {
			candidates := append([]ObservedState(nil), live...)
			sort.Slice(candidates, func(i, j int) bool {
				pi, pj := retirePriority(candidates[i].Lifecycle), retirePriority(candidates[j].Lifecycle)
				if pi != pj {
					return pi > pj
				}
				return candidates[i].InstanceID < candidates[j].InstanceID
			})
			for _, cand := range candidates[:excess] {
				retiring[cand.InstanceID] = struct{}{}
			}
		}
		if uint32(len(live)) < group.Replicas {
			deficit := int(group.Replicas - uint32(len(live)))
			for i := 0; i < deficit; i++ {
				a := base(ActionCreateInstance, group.GroupID, "", desired.Generation, group.Revision)
				a.IdempotencyKey = actionKey(desired.ClusterID, desired.Generation, group.GroupID, ActionCreateInstance, fmt.Sprintf("#%d", i))
				if err := appendAction(a); err != nil {
					return nil, err
				}
			}
		}
		for _, obs := range live {
			if _, ret := retiring[obs.InstanceID]; ret {
				a := base(ActionRetireInstance, group.GroupID, obs.InstanceID, desired.Generation, group.Revision)
				a.IdempotencyKey = actionKey(desired.ClusterID, desired.Generation, group.GroupID, ActionRetireInstance, obs.InstanceID)
				if err := appendAction(a); err != nil {
					return nil, err
				}
				continue
			}
			drift := obs.Generation != desired.Generation || !obs.Revision.Equal(group.Revision)
			if !drift {
				continue
			}
			kind := ActionHoldInstance
			if obs.Lifecycle == LifecycleActive || obs.Lifecycle == LifecyclePending {
				kind = ActionUpdateInstance
			}
			a := base(kind, group.GroupID, obs.InstanceID, desired.Generation, group.Revision)
			a.IdempotencyKey = actionKey(desired.ClusterID, desired.Generation, group.GroupID, kind, obs.InstanceID)
			if err := appendAction(a); err != nil {
				return nil, err
			}
		}
	}

	// Group yang tidak lagi diinginkan: pensiunkan semua instance aktifnya.
	for groupID, groupObs := range byGroup {
		if _, wanted := desiredGroups[groupID]; wanted {
			continue
		}
		for _, obs := range groupObs {
			if obs.Lifecycle == LifecycleRetired {
				continue
			}
			a := base(ActionRetireInstance, groupID, obs.InstanceID, desired.Generation, Revision{})
			a.IdempotencyKey = actionKey(desired.ClusterID, desired.Generation, groupID, ActionRetireInstance, obs.InstanceID)
			if err := appendAction(a); err != nil {
				return nil, err
			}
		}
	}

	sort.SliceStable(actions, func(i, j int) bool {
		if actions[i].GroupID != actions[j].GroupID {
			return actions[i].GroupID < actions[j].GroupID
		}
		if ri, rj := actionKindRank(actions[i].Kind), actionKindRank(actions[j].Kind); ri != rj {
			return ri < rj
		}
		if actions[i].InstanceID != actions[j].InstanceID {
			return actions[i].InstanceID < actions[j].InstanceID
		}
		return actions[i].IdempotencyKey < actions[j].IdempotencyKey
	})
	return actions, nil
}
