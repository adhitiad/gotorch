package fleet

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// Rollback menerapkan kembali revisi known-good terakhir yang berbeda
// dari deployment aktif saat ini, secara transaksional seperti Apply
// (generation+1 lewat PutDesired; kegagalan membatalkan segalanya).
// Rollback tanpa target known-good ditolak ErrNoKnownGoodDeployment.
func (s *DeploymentService) Rollback(ctx context.Context, clusterID, groupID string) (DeploymentRecord, error) {
	if err := checkContext(ctx); err != nil {
		return DeploymentRecord{}, err
	}
	now := s.now()
	deny := func(reason string, err error) (DeploymentRecord, error) {
		s.emit(DeploymentAuditEvent{
			Time: now, Action: "fleet.deploy.rollback",
			ClusterID: clusterID, GroupID: groupID,
			Outcome: "denied", Reason: reason,
		})
		return DeploymentRecord{}, err
	}
	if !validID(clusterID) || !validID(groupID) {
		return deny("invalid-request", fmt.Errorf("%w: invalid cluster or group id", errs.ErrInvalidArgument))
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	key := deploymentKey(clusterID, groupID)
	current, ok := s.current[key]
	if !ok {
		return deny("not-found", fmt.Errorf("%w: cluster %q group %q", ErrDeploymentNotFound, clusterID, groupID))
	}
	var target *DeploymentRecord
	for i := len(s.history[key]) - 1; i >= 0; i-- {
		candidate := s.history[key][i]
		if candidate != current && candidate.KnownGood {
			target = candidate
			break
		}
	}
	if target == nil {
		return deny("no-known-good", fmt.Errorf("%w: cluster %q group %q", ErrNoKnownGoodDeployment, clusterID, groupID))
	}
	desired, hasDesired := s.store.Desired()
	if !hasDesired {
		return deny("no-desired-state", fmt.Errorf("%w: rollback requires a desired state", errs.ErrInvalidState))
	}
	groupIndex := -1
	for i, group := range desired.Groups {
		if group.GroupID == groupID {
			groupIndex = i
			break
		}
	}
	if groupIndex < 0 {
		return deny("group-not-permitted", fmt.Errorf("%w: group %q is not in desired state", ErrEnrollmentDenied, groupID))
	}
	if desired.Generation == ^uint64(0) {
		return deny("generation-overflow", fmt.Errorf("%w: desired generation overflow", errs.ErrInvalidState))
	}
	next := cloneDesired(desired)
	next.Generation++
	next.Groups[groupIndex].Revision = cloneRevision(target.Revision)
	stored, err := s.store.PutDesired(ctx, next)
	if err != nil {
		s.emit(DeploymentAuditEvent{
			Time: now, Action: "fleet.deploy.rollback", ManifestID: current.ManifestID,
			ClusterID: clusterID, GroupID: groupID,
			Outcome: "error", Reason: "desired-conflict",
		})
		return DeploymentRecord{}, err
	}
	current.Superseded = true
	record := &DeploymentRecord{
		SchemaVersion:  DeploymentSchemaVersion,
		ManifestID:     target.ManifestID,
		ClusterID:      target.ClusterID,
		GroupID:        target.GroupID,
		Revision:       cloneRevision(target.Revision),
		Platform:       target.Platform,
		APIVersion:     target.APIVersion,
		Generation:     stored.Generation,
		SignatureState: target.SignatureState,
		AppliedAt:      now,
		KnownGood:      true,
		RolledBackFrom: current.ManifestID,
	}
	s.current[key] = record
	s.history[key] = append(s.history[key], record)
	s.trimHistory(key)
	s.emit(DeploymentAuditEvent{
		Time: now, Action: "fleet.deploy.rollback", ManifestID: record.ManifestID,
		ClusterID: clusterID, GroupID: groupID, Generation: stored.Generation,
		Outcome: "ok",
	})
	return cloneDeploymentRecord(record), nil
}
