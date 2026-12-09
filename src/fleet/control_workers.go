package fleet

import (
	"net/http"
)

// WorkerView adalah tampilan inspect satu worker: enrollment-nya
// digabung status karantina dan drain dari layanan terkait. Field
// drain kosong bila koordinator rollout tidak dikonfigurasi.
type WorkerView struct {
	Enrollment     EnrollmentRecord `json:"enrollment"`
	Quarantined    bool             `json:"quarantined"`
	Draining       bool             `json:"draining"`
	DrainState     string           `json:"drain_state,omitempty"`
	ActiveSessions int              `json:"active_sessions,omitempty"`
	Streaming      int              `json:"streaming,omitempty"`
}

func (cp *ControlPlane) workerView(record EnrollmentRecord) WorkerView {
	view := WorkerView{Enrollment: record}
	if ledger := cp.ledger(); ledger != nil {
		view.Quarantined = ledger.Active(record.ClusterID, record.GroupID, record.InstanceID)
	}
	if cp.Rollout != nil {
		view.Draining = cp.Rollout.Draining(record.ClusterID, record.GroupID, record.InstanceID)
		if drain, ok := cp.Rollout.Drain(record.ClusterID, record.GroupID, record.InstanceID); ok {
			view.DrainState = string(drain.State)
			view.ActiveSessions = drain.CurrentSessions
			view.Streaming = drain.CurrentStreaming
		}
	}
	return view
}

func (cp *ControlPlane) handleListWorkers(w http.ResponseWriter, r *http.Request) {
	if cp.Enrollments == nil {
		writeNotConfigured(w)
		return
	}
	clusterID := r.PathValue("clusterID")
	views := make([]WorkerView, 0)
	for _, record := range cp.Enrollments.ListEnrollments() {
		if record.ClusterID == clusterID {
			views = append(views, cp.workerView(record))
		}
	}
	writeControlJSON(w, http.StatusOK, views)
}

func (cp *ControlPlane) handleGetWorker(w http.ResponseWriter, r *http.Request) {
	if cp.Enrollments == nil {
		writeNotConfigured(w)
		return
	}
	record, ok := cp.Enrollments.Enrollment(r.PathValue("clusterID"), r.PathValue("groupID"), r.PathValue("instanceID"))
	if !ok {
		writeControlError(w, http.StatusNotFound, "not_found", "worker enrollment not found")
		return
	}
	writeControlJSON(w, http.StatusOK, cp.workerView(record))
}

type enrollControlRequest struct {
	RequestID       string          `json:"request_id"`
	Config          BootstrapConfig `json:"config"`
	BootstrapSecret string          `json:"bootstrap_secret"`
}

type enrollControlResponse struct {
	Record          EnrollmentRecord `json:"record"`
	WorkerSecret    string           `json:"worker_secret,omitempty"`
	AlreadyEnrolled bool             `json:"already_enrolled"`
}

func (cp *ControlPlane) handleEnroll(w http.ResponseWriter, r *http.Request) {
	if cp.Enrollments == nil {
		writeNotConfigured(w)
		return
	}
	var request enrollControlRequest
	if !readControlJSON(w, r, &request) {
		return
	}
	if request.Config.ClusterID != r.PathValue("clusterID") ||
		request.Config.GroupID != r.PathValue("groupID") ||
		request.Config.InstanceID != r.PathValue("instanceID") {
		writeControlError(w, http.StatusBadRequest, "invalid_request", "body config identity does not match path identity")
		return
	}
	// Secret bootstrap hanya ada di badan request ini; ia diteruskan
	// ke layanan enrollment dan tidak pernah masuk respons atau audit.
	result, err := cp.Enrollments.Enroll(r.Context(), request.Config, request.RequestID, request.BootstrapSecret)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeControlJSON(w, http.StatusOK, enrollControlResponse{
		Record: result.Record, WorkerSecret: result.Issued.Secret(),
		AlreadyEnrolled: result.AlreadyEnrolled,
	})
}

type reportRevisionControlRequest struct {
	Revision   Revision `json:"revision"`
	Generation uint64   `json:"generation"`
}

// handleReportRevision mencatat revisi eksak yang dilaporkan worker
// berjalan (sudah terikat lewat requireWorkerBinding). Inilah saluran
// bukti yang membuat deployment berubah dari pending menjadi ready.
func (cp *ControlPlane) handleReportRevision(w http.ResponseWriter, r *http.Request) {
	if cp.Deployments == nil {
		writeNotConfigured(w)
		return
	}
	var request reportRevisionControlRequest
	if !readControlJSON(w, r, &request) {
		return
	}
	view, err := cp.Deployments.ReportWorkerRevision(r.Context(),
		r.PathValue("clusterID"), r.PathValue("groupID"), r.PathValue("instanceID"),
		request.Revision, request.Generation)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeControlJSON(w, http.StatusOK, view)
}

type drainControlRequest struct {
	ActiveSessions int `json:"active_sessions"`
	Streaming      int `json:"streaming"`
}

func (cp *ControlPlane) handleDrain(w http.ResponseWriter, r *http.Request) {
	if cp.Rollout == nil {
		writeNotConfigured(w)
		return
	}
	var request drainControlRequest
	if !readControlJSON(w, r, &request) {
		return
	}
	record, err := cp.Rollout.StartDrain(r.Context(),
		r.PathValue("clusterID"), r.PathValue("groupID"), r.PathValue("instanceID"),
		SessionLoad{Active: request.ActiveSessions, Streaming: request.Streaming})
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeControlJSON(w, http.StatusOK, record)
}

func (cp *ControlPlane) handleDrainProgress(w http.ResponseWriter, r *http.Request) {
	if cp.Rollout == nil {
		writeNotConfigured(w)
		return
	}
	var request drainControlRequest
	if !readControlJSON(w, r, &request) {
		return
	}
	record, err := cp.Rollout.UpdateDrainLoad(r.Context(),
		r.PathValue("clusterID"), r.PathValue("groupID"), r.PathValue("instanceID"),
		SessionLoad{Active: request.ActiveSessions, Streaming: request.Streaming})
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeControlJSON(w, http.StatusOK, record)
}

type releaseControlRequest struct {
	Models  []ModelRef `json:"models,omitempty"`
	KVBytes int64      `json:"kv_bytes"`
}

func (cp *ControlPlane) handleRelease(w http.ResponseWriter, r *http.Request) {
	if cp.Rollout == nil {
		writeNotConfigured(w)
		return
	}
	var request releaseControlRequest
	if !readControlJSON(w, r, &request) {
		return
	}
	record, err := cp.Rollout.ReleaseResources(r.Context(),
		r.PathValue("clusterID"), r.PathValue("groupID"), r.PathValue("instanceID"),
		request.Models, request.KVBytes)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeControlJSON(w, http.StatusOK, record)
}

func (cp *ControlPlane) handleRetire(w http.ResponseWriter, r *http.Request) {
	if cp.Rollout == nil || cp.Enrollments == nil {
		writeNotConfigured(w)
		return
	}
	clusterID, groupID, instanceID := r.PathValue("clusterID"), r.PathValue("groupID"), r.PathValue("instanceID")
	auth, _ := authFromContext(r)
	if !auth.authenticated.Credential.AllowsAction(ActionFleetRevoke) {
		writeControlError(w, http.StatusForbidden, "forbidden", "retire also requires the fleet:revoke action on the operator credential")
		return
	}
	drain, ok := cp.Rollout.Drain(clusterID, groupID, instanceID)
	cleaned := ok && (drain.State == DrainStateCompleted ||
		(drain.State == DrainStateTimedOutFailed && drain.SessionsCleaned))
	if !cleaned {
		writeControlError(w, http.StatusConflict, "conflict", "worker cannot be retired before its drain completes cleanup")
		return
	}
	record, err := cp.Enrollments.RevokeEnrollment(r.Context(), clusterID, groupID, instanceID, auth.token)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeControlJSON(w, http.StatusOK, record)
}

type requalifyControlRequest struct {
	HealthyStreak    int         `json:"healthy_streak"`
	LatestKind       FailureKind `json:"latest_kind"`
	LatestAssessedAt string      `json:"latest_assessed_at"`
	OperatorApproved bool        `json:"operator_approved"`
}

func (cp *ControlPlane) handleRequalify(w http.ResponseWriter, r *http.Request) {
	if cp.Failures == nil {
		writeNotConfigured(w)
		return
	}
	var request requalifyControlRequest
	if !readControlJSON(w, r, &request) {
		return
	}
	if err := request.LatestKind.Validate(); err != nil {
		writeControlError(w, http.StatusBadRequest, "invalid_request", "invalid latest_kind")
		return
	}
	assessedAt, err := parseControlTime(request.LatestAssessedAt)
	if err != nil {
		writeControlError(w, http.StatusBadRequest, "invalid_request", "latest_assessed_at must be RFC3339")
		return
	}
	record, err := cp.Failures.Requalify(r.Context(), RequalificationRequest{
		ClusterID: r.PathValue("clusterID"), GroupID: r.PathValue("groupID"), InstanceID: r.PathValue("instanceID"),
		HealthyStreak: request.HealthyStreak, LatestKind: request.LatestKind,
		LatestAssessedAt: assessedAt, OperatorApproved: request.OperatorApproved,
	})
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeControlJSON(w, http.StatusOK, record)
}
