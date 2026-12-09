package fleet

import (
	"context"
	"fmt"
	"sort"

	"github.com/adhitiad/gotorch/src/errs"
)

// Step menghitung satu langkah rollout terbatas dari snapshot instance
// terbaru. Koordinator adalah planner langkah: pemanggil mengeksekusi
// aksi yang dikembalikan, lalu memanggil Step lagi dengan snapshot
// baru. Memanggil Step dua kali atas snapshot yang sama dapat
// mengeluarkan aksi create yang sama; snapshot wajib selalu segar
// sesudah aksi dieksekusi.
//
// Batas yang ditegakkan pada setiap langkah, dari snapshot yang sama:
//   - total instance hasil langkah tidak pernah melebihi
//     desiredReplicas + MaxSurge;
//   - instance yang mulai di-drain dibatasi agar instance ready yang
//     tersisa tidak turun di bawah desiredReplicas-MaxUnavailable;
//     dengan MaxUnavailable=0 drain hanya dimulai sesudah surge
//     replacements ready;
//   - retire_instance hanya untuk instance lama yang drain-nya
//     selesai bersih (completed, atau timed_out_failed dengan cleanup
//     terkonfirmasi) — pekerjaan yang diterima tidak pernah diputus
//     senyap oleh planner.
//
// Urutan aksi dalam satu langkah: retire (yang sudah bersih), create
// (surge), drain (mulai menguras). Status blocked berarti tidak ada
// aksi yang dapat dilakukan dari snapshot ini (menunggu instance baru
// muncul/siap dari enrollment), bukan error.
func (c *RolloutCoordinator) Step(ctx context.Context, clusterID, groupID string, instances []RolloutInstance) ([]RolloutAction, RolloutStatus, error) {
	if err := checkContext(ctx); err != nil {
		return nil, RolloutStatus{}, err
	}
	if !validID(clusterID) || !validID(groupID) {
		return nil, RolloutStatus{}, fmt.Errorf("%w: invalid cluster or group id", errs.ErrInvalidArgument)
	}
	if len(instances) > maxObservedInPlan {
		return nil, RolloutStatus{}, fmt.Errorf("%w: instances %d exceeds limit %d", errs.ErrResourceExhausted, len(instances), maxObservedInPlan)
	}
	seen := make(map[string]struct{}, len(instances))
	for _, instance := range instances {
		if !validID(instance.InstanceID) {
			return nil, RolloutStatus{}, fmt.Errorf("%w: invalid instance id %q", errs.ErrInvalidArgument, instance.InstanceID)
		}
		if _, dup := seen[instance.InstanceID]; dup {
			return nil, RolloutStatus{}, fmt.Errorf("%w: duplicate instance %q", errs.ErrInvalidArgument, instance.InstanceID)
		}
		seen[instance.InstanceID] = struct{}{}
		if err := instance.Lifecycle.Validate(); err != nil {
			return nil, RolloutStatus{}, err
		}
		if err := instance.Revision.Validate(); err != nil {
			return nil, RolloutStatus{}, fmt.Errorf("instance %q: %w", instance.InstanceID, err)
		}
		if instance.ActiveSessions < 0 || instance.Streaming < 0 {
			return nil, RolloutStatus{}, fmt.Errorf("%w: instance %q session load must be non-negative", errs.ErrInvalidArgument, instance.InstanceID)
		}
	}
	// Salin sebelum sort: Step tidak boleh memutasi slice pemanggil.
	instances = append([]RolloutInstance(nil), instances...)
	sort.Slice(instances, func(i, j int) bool { return instances[i].InstanceID < instances[j].InstanceID })

	c.mu.Lock()
	defer c.mu.Unlock()
	key := deploymentKey(clusterID, groupID)
	state, ok := c.rollouts[key]
	if !ok {
		return nil, RolloutStatus{}, fmt.Errorf("%w: cluster %q group %q", ErrRolloutNotFound, clusterID, groupID)
	}
	now := c.now()

	atTargetRevision := func(instance RolloutInstance) bool {
		return instance.Generation >= state.generation && instance.Revision.Equal(state.target)
	}
	atTargetReady := 0
	for _, instance := range instances {
		if instance.Ready && instance.Lifecycle == LifecycleActive && atTargetRevision(instance) {
			atTargetReady++
		}
	}

	actions := make([]RolloutAction, 0)
	retiring := make(map[string]struct{})
	for _, instance := range instances {
		if instance.Lifecycle == LifecycleRetired {
			continue
		}
		drain, hasDrain := c.drains[enrollmentKey(clusterID, groupID, instance.InstanceID)]
		if !hasDrain || atTargetRevision(instance) {
			continue
		}
		cleaned := drain.State == DrainStateCompleted ||
			(drain.State == DrainStateTimedOutFailed && drain.SessionsCleaned)
		if cleaned {
			retiring[instance.InstanceID] = struct{}{}
			actions = append(actions, RolloutAction{
				Kind:      RolloutActionRetireInstance,
				ClusterID: clusterID, GroupID: groupID, InstanceID: instance.InstanceID,
				TargetRevision: cloneRevision(state.target), TargetGeneration: state.generation,
			})
		}
	}

	projectedTotal := len(instances) - len(retiring)
	surgeCap := int(state.desiredReplicas) + int(c.policy.MaxSurge)
	need := int(state.desiredReplicas) - atTargetReady
	if createCount := minInt(surgeCap-projectedTotal, need); createCount > 0 {
		actions = append(actions, RolloutAction{
			Kind:      RolloutActionCreateInstance,
			ClusterID: clusterID, GroupID: groupID, Count: createCount,
			TargetRevision: cloneRevision(state.target), TargetGeneration: state.generation,
		})
	}

	available := 0
	for _, instance := range instances {
		if _, ret := retiring[instance.InstanceID]; ret {
			continue
		}
		if instance.Ready && instance.Lifecycle == LifecycleActive && !c.drainingLocked(clusterID, groupID, instance.InstanceID) {
			available++
		}
	}
	floor := int(state.desiredReplicas) - int(c.policy.MaxUnavailable)
	allowed := available - floor
	if allowed > 0 {
		for _, instance := range instances {
			if allowed == 0 {
				break
			}
			if atTargetRevision(instance) || !instance.Ready || instance.Lifecycle != LifecycleActive {
				continue
			}
			if c.drainingLocked(clusterID, groupID, instance.InstanceID) {
				continue
			}
			if _, ret := retiring[instance.InstanceID]; ret {
				continue
			}
			c.startDrainLocked(clusterID, groupID, instance.InstanceID,
				SessionLoad{Active: instance.ActiveSessions, Streaming: instance.Streaming}, now)
			actions = append(actions, RolloutAction{
				Kind:      RolloutActionDrainInstance,
				ClusterID: clusterID, GroupID: groupID, InstanceID: instance.InstanceID,
				TargetRevision: cloneRevision(state.target), TargetGeneration: state.generation,
			})
			allowed--
		}
	}

	// Instance lama yang tidak ready (active tapi belum siap, atau
	// masih pending) tidak menyumbang availability, jadi men-drain-nya
	// tidak pernah melanggar floor: selalu boleh dimulai (dan tanpa
	// ini rollout dapat macet blocked selamanya).
	for _, instance := range instances {
		if atTargetRevision(instance) || instance.Ready ||
			(instance.Lifecycle != LifecycleActive && instance.Lifecycle != LifecyclePending) {
			continue
		}
		if c.drainingLocked(clusterID, groupID, instance.InstanceID) {
			continue
		}
		if _, ret := retiring[instance.InstanceID]; ret {
			continue
		}
		c.startDrainLocked(clusterID, groupID, instance.InstanceID,
			SessionLoad{Active: instance.ActiveSessions, Streaming: instance.Streaming}, now)
		actions = append(actions, RolloutAction{
			Kind:      RolloutActionDrainInstance,
			ClusterID: clusterID, GroupID: groupID, InstanceID: instance.InstanceID,
			TargetRevision: cloneRevision(state.target), TargetGeneration: state.generation,
		})
	}

	status := RolloutStatus{
		ClusterID: clusterID, GroupID: groupID,
		TargetRevision: cloneRevision(state.target), Generation: state.generation,
		DesiredReplicas: state.desiredReplicas,
		AtTarget:        atTargetReady, TotalInstances: len(instances),
	}
	switch {
	case atTargetReady >= int(state.desiredReplicas) && len(instances) == int(state.desiredReplicas) && len(actions) == 0:
		status.State = "complete"
		if !state.complete {
			state.complete = true
			c.emit(RolloutAuditEvent{
				Time: now, Action: "fleet.rollout.complete",
				ClusterID: clusterID, GroupID: groupID, Generation: state.generation, Outcome: "ok",
			})
		}
	case len(actions) > 0:
		status.State = "running"
		state.complete = false
	default:
		status.State = "blocked"
		state.complete = false
	}
	return actions, status, nil
}

func (c *RolloutCoordinator) drainingLocked(clusterID, groupID, instanceID string) bool {
	record, ok := c.drains[enrollmentKey(clusterID, groupID, instanceID)]
	return ok && record.State == DrainStateDraining
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
