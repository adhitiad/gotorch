package fleet

import (
	"net/http"
)

type applyDeploymentControlRequest struct {
	Manifest DeploymentManifest `json:"manifest"`
	Reports  []CapabilityReport `json:"reports,omitempty"`
}

func (cp *ControlPlane) handleApplyDeployment(w http.ResponseWriter, r *http.Request) {
	if cp.Deployments == nil {
		writeNotConfigured(w)
		return
	}
	var request applyDeploymentControlRequest
	if !readControlJSON(w, r, &request) {
		return
	}
	if request.Manifest.ClusterID != r.PathValue("clusterID") ||
		request.Manifest.GroupID != r.PathValue("groupID") {
		writeControlError(w, http.StatusBadRequest, "invalid_request", "manifest identity does not match path identity")
		return
	}
	record, err := cp.Deployments.Apply(r.Context(), request.Manifest, PreflightInput{Reports: request.Reports})
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeControlJSON(w, http.StatusOK, record)
}

func (cp *ControlPlane) handleDeploymentStatus(w http.ResponseWriter, r *http.Request) {
	if cp.Deployments == nil {
		writeNotConfigured(w)
		return
	}
	view, err := cp.Deployments.Status(r.Context(), r.PathValue("clusterID"), r.PathValue("groupID"))
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeControlJSON(w, http.StatusOK, view)
}

func (cp *ControlPlane) handleDeploymentHistory(w http.ResponseWriter, r *http.Request) {
	if cp.Deployments == nil {
		writeNotConfigured(w)
		return
	}
	writeControlJSON(w, http.StatusOK, cp.Deployments.History(r.PathValue("clusterID"), r.PathValue("groupID")))
}

func (cp *ControlPlane) handleRollback(w http.ResponseWriter, r *http.Request) {
	if cp.Deployments == nil {
		writeNotConfigured(w)
		return
	}
	// Badan request rollback kosong secara desain.
	record, err := cp.Deployments.Rollback(r.Context(), r.PathValue("clusterID"), r.PathValue("groupID"))
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeControlJSON(w, http.StatusOK, record)
}

func (cp *ControlPlane) handleRolloutStatus(w http.ResponseWriter, r *http.Request) {
	if cp.Rollout == nil {
		writeNotConfigured(w)
		return
	}
	status, ok := cp.Rollout.Status(r.PathValue("clusterID"), r.PathValue("groupID"))
	if !ok {
		writeControlError(w, http.StatusNotFound, "not_found", "no active rollout for group")
		return
	}
	writeControlJSON(w, http.StatusOK, status)
}

func (cp *ControlPlane) handleQuarantineList(w http.ResponseWriter, r *http.Request) {
	ledger := cp.ledger()
	if ledger == nil {
		writeNotConfigured(w)
		return
	}
	clusterID, groupID := r.PathValue("clusterID"), r.PathValue("groupID")
	out := make([]QuarantineRecord, 0)
	for _, record := range ledger.ActiveList() {
		if record.ClusterID == clusterID && record.GroupID == groupID {
			out = append(out, record)
		}
	}
	writeControlJSON(w, http.StatusOK, out)
}
