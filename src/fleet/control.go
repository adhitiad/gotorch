package fleet

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/credential"
	"github.com/adhitiad/gotorch/src/errs"
)

// Action control-plane fleet untuk credential operator. Setiap rute
// mensyaratkan tepat satu action ini pada credential yang disajikan;
// daftar kosong (default credential) tidak memberi akses apa pun.
const (
	ActionFleetInspect   authz.Action = "fleet:inspect"
	ActionFleetConfigure authz.Action = "fleet:configure"
	// ActionFleetEnroll (enrollment_types.go) juga dipakai sebagai
	// action operator pada endpoint enroll control-plane: operator
	// yang boleh menjalankan enrollment adalah pemegang credential
	// dengan action yang sama dengan secret bootstrap yang ditukar.
	ActionFleetDeploy    authz.Action = "fleet:deploy"
	ActionFleetRollback  authz.Action = "fleet:rollback"
	ActionFleetDrain     authz.Action = "fleet:drain"
	ActionFleetRetire    authz.Action = "fleet:retire"
	ActionFleetRequalify authz.Action = "fleet:requalify"
)

// maxControlBodyBytes membatasi badan request control-plane.
const maxControlBodyBytes = 1 << 20

// ControlPlane adalah komposisi layanan fleet untuk HTTP handler
// control-plane. Credentials dan Store wajib; layanan lain opsional
// tetapi rute yang membutuhkannya menjawab 501 bila absen, bukan
// berperilaku diam-diam.
//
// Handler ini TIDAK membuka listener dan TIDAK menyelesaikan TLS:
// aplikasi yang memanggil Handler() memasangnya pada http.Server
// mereka sendiri (diwajibkan HTTPS/mTLS untuk deployment jaringan,
// karena respons enroll memuat secret worker sekali pakai). Tidak ada
// operasi di handler ini yang mengeksekusi perintah pada host remote;
// semua aksi adalah pemanggilan terstruktur ke layanan fleet di atas.
type ControlPlane struct {
	Credentials credential.Manager
	Store       DesiredStore
	Enrollments *EnrollmentService
	Deployments *DeploymentService
	Rollout     *RolloutCoordinator
	Failures    *FailureCoordinator
	// Ledger, bila diisi, adalah sumber data karantina untuk tampilan
	// inspect. Bila kosong, ledger diambil dari Failures bila ada.
	Ledger *QuarantineLedger
	Now    func() time.Time
}

type controlContextKey struct{}

type controlAuth struct {
	authenticated credential.Authenticated
	token         string
}

// NewControlPlane memvalidasi komposisi minimal dan mengembalikan
// ControlPlane yang siap Handler().
func NewControlPlane(plane ControlPlane) (*ControlPlane, error) {
	if plane.Credentials == nil {
		return nil, fmt.Errorf("%w: control plane requires a credential manager", errs.ErrInvalidArgument)
	}
	if plane.Store == nil {
		return nil, fmt.Errorf("%w: control plane requires a desired store", errs.ErrInvalidArgument)
	}
	if plane.Now == nil {
		plane.Now = time.Now
	}
	return &plane, nil
}

func (cp *ControlPlane) ledger() *QuarantineLedger {
	if cp.Ledger != nil {
		return cp.Ledger
	}
	if cp.Failures != nil {
		return cp.Failures.Ledger()
	}
	return nil
}

func (cp *ControlPlane) now() time.Time { return cp.Now() }

// Handler membangun mux control-plane berversi /fleet/v1 dengan
// autentikasi per-rute. Rute data-plane inference tidak ada di sini
// dan tidak akan pernah ditambahkan: control plane terpisah total
// dari jalur request model.
func (cp *ControlPlane) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /fleet/v1/healthz", cp.handleHealth)
	mux.HandleFunc("GET /fleet/v1/diagnostics", cp.requireAction(ActionFleetInspect, cp.handleDiagnostics))

	mux.HandleFunc("GET /fleet/v1/clusters/{clusterID}/desired", cp.requireAction(ActionFleetInspect, cp.handleGetDesired))
	mux.HandleFunc("PUT /fleet/v1/clusters/{clusterID}/desired", cp.requireAction(ActionFleetConfigure, cp.handlePutDesired))

	mux.HandleFunc("GET /fleet/v1/clusters/{clusterID}/workers", cp.requireAction(ActionFleetInspect, cp.handleListWorkers))
	mux.HandleFunc("GET /fleet/v1/clusters/{clusterID}/groups/{groupID}/instances/{instanceID}", cp.requireAction(ActionFleetInspect, cp.handleGetWorker))
	mux.HandleFunc("POST /fleet/v1/clusters/{clusterID}/groups/{groupID}/instances/{instanceID}/enroll", cp.requireAction(ActionFleetEnroll, cp.handleEnroll))
	mux.HandleFunc("POST /fleet/v1/clusters/{clusterID}/groups/{groupID}/instances/{instanceID}/drain", cp.requireAction(ActionFleetDrain, cp.handleDrain))
	mux.HandleFunc("POST /fleet/v1/clusters/{clusterID}/groups/{groupID}/instances/{instanceID}/drain-progress", cp.requireAction(ActionFleetDrain, cp.handleDrainProgress))
	mux.HandleFunc("POST /fleet/v1/clusters/{clusterID}/groups/{groupID}/instances/{instanceID}/release", cp.requireAction(ActionFleetDrain, cp.handleRelease))
	mux.HandleFunc("POST /fleet/v1/clusters/{clusterID}/groups/{groupID}/instances/{instanceID}/retire", cp.requireAction(ActionFleetRetire, cp.handleRetire))
	mux.HandleFunc("POST /fleet/v1/clusters/{clusterID}/groups/{groupID}/instances/{instanceID}/requalify", cp.requireAction(ActionFleetRequalify, cp.handleRequalify))
	mux.HandleFunc("POST /fleet/v1/clusters/{clusterID}/groups/{groupID}/instances/{instanceID}/report-revision", cp.requireWorkerBinding(cp.handleReportRevision))

	mux.HandleFunc("POST /fleet/v1/clusters/{clusterID}/groups/{groupID}/deployments", cp.requireAction(ActionFleetDeploy, cp.handleApplyDeployment))
	mux.HandleFunc("GET /fleet/v1/clusters/{clusterID}/groups/{groupID}/deployment", cp.requireAction(ActionFleetInspect, cp.handleDeploymentStatus))
	mux.HandleFunc("GET /fleet/v1/clusters/{clusterID}/groups/{groupID}/deployment/history", cp.requireAction(ActionFleetInspect, cp.handleDeploymentHistory))
	mux.HandleFunc("POST /fleet/v1/clusters/{clusterID}/groups/{groupID}/deployment/rollback", cp.requireAction(ActionFleetRollback, cp.handleRollback))
	mux.HandleFunc("GET /fleet/v1/clusters/{clusterID}/groups/{groupID}/rollout", cp.requireAction(ActionFleetInspect, cp.handleRolloutStatus))
	mux.HandleFunc("GET /fleet/v1/clusters/{clusterID}/groups/{groupID}/quarantine", cp.requireAction(ActionFleetInspect, cp.handleQuarantineList))

	return http.MaxBytesHandler(mux, maxControlBodyBytes)
}

// bearerToken mengekstrak token dari header Authorization. Token
// tidak pernah dicatat; nilai di luar format Bearer dianggap absen.
func bearerToken(header string) string {
	token, found := strings.CutPrefix(strings.TrimSpace(header), "Bearer ")
	if !found {
		return ""
	}
	return strings.TrimSpace(token)
}

// requireAction membungkus handler dengan autentikasi credential dan
// pemeriksaan action. Secret hasil rotasi (ViaPreviousSecret) ditolak
// konsisten dengan gerbang fleet lain.
func (cp *ControlPlane) requireAction(action authz.Action, next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		token := bearerToken(r.Header.Get("Authorization"))
		if token == "" {
			writeControlError(w, http.StatusUnauthorized, "unauthorized", "missing bearer credential")
			return
		}
		authenticated, err := cp.Credentials.Authenticate(r.Context(), token)
		if err != nil || authenticated.ViaPreviousSecret || authenticated.Validate() != nil {
			writeControlError(w, http.StatusUnauthorized, "unauthorized", "invalid bearer credential")
			return
		}
		if !authenticated.Credential.AllowsAction(action) {
			writeControlError(w, http.StatusForbidden, "forbidden", "credential lacks required action")
			return
		}
		ctx := context.WithValue(r.Context(), controlContextKey{}, controlAuth{authenticated: authenticated, token: token})
		next(w, r.WithContext(ctx))
	}
}

// requireWorkerBinding membungkus handler yang hanya boleh dipanggil
// worker terautentikasi itu sendiri: bearer token diverifikasi
// sebagai secret worker (EnrollmentService.AuthenticateWorker) dan
// binding hasilnya wajib sama dengan identitas pada path. Ini adalah
// satu-satunya rute control-plane yang diautentikasi credential
// worker, bukan operator.
func (cp *ControlPlane) requireWorkerBinding(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if cp.Enrollments == nil {
			writeNotConfigured(w)
			return
		}
		token := bearerToken(r.Header.Get("Authorization"))
		if token == "" {
			writeControlError(w, http.StatusUnauthorized, "unauthorized", "missing bearer credential")
			return
		}
		binding, err := cp.Enrollments.AuthenticateWorker(r.Context(), token)
		if err != nil {
			writeControlError(w, http.StatusUnauthorized, "unauthorized", "invalid worker credential")
			return
		}
		if binding.ClusterID != r.PathValue("clusterID") ||
			binding.GroupID != r.PathValue("groupID") ||
			binding.InstanceID != r.PathValue("instanceID") {
			writeControlError(w, http.StatusForbidden, "forbidden", "worker binding does not match path identity")
			return
		}
		next(w, r)
	}
}

func authFromContext(r *http.Request) (controlAuth, bool) {
	auth, ok := r.Context().Value(controlContextKey{}).(controlAuth)
	return auth, ok
}

type controlErrorBody struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

type controlErrorEnvelope struct {
	Error controlErrorBody `json:"error"`
}

func writeControlError(w http.ResponseWriter, status int, code, message string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(controlErrorEnvelope{Error: controlErrorBody{Code: code, Message: message}})
}

func writeControlJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(value)
}

// writeServiceError memetakan error layanan menjadi status HTTP.
// Pesan untuk error terpetakan berasal dari layanan (tidak memuat
// secret); error tak dikenal menjadi 500 generik tanpa detail.
func writeServiceError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, ErrAlreadyEnrolled), errors.Is(err, ErrGenerationConflict),
		errors.Is(err, ErrRequestConflict), errors.Is(err, ErrOperationConflict),
		errors.Is(err, ErrStaleState), errors.Is(err, ErrResourceReleaseBlocked),
		errors.Is(err, ErrNoKnownGoodDeployment), errors.Is(err, ErrDrainAlreadyActive),
		errors.Is(err, ErrRolloutAlreadyActive), errors.Is(err, ErrCheckpointNotSafe),
		errors.Is(err, errs.ErrInvalidState):
		writeControlError(w, http.StatusConflict, "conflict", err.Error())
	case errors.Is(err, ErrEnrollmentNotFound), errors.Is(err, ErrDeploymentNotFound),
		errors.Is(err, ErrRolloutNotFound), errors.Is(err, ErrQuarantineNotFound),
		errors.Is(err, ErrCheckpointNotFound), errors.Is(err, ErrOperationNotFound),
		errors.Is(err, ErrDrainNotFound):
		writeControlError(w, http.StatusNotFound, "not_found", err.Error())
	case errors.Is(err, ErrPreflightFailed):
		writeControlError(w, http.StatusUnprocessableEntity, "preflight_failed", err.Error())
	case errors.Is(err, ErrInvalidDeploymentSignature):
		writeControlError(w, http.StatusForbidden, "signature_invalid", err.Error())
	case errors.Is(err, ErrRetryBudgetExhausted), errors.Is(err, errs.ErrResourceExhausted):
		writeControlError(w, http.StatusTooManyRequests, "budget_exhausted", err.Error())
	case errors.Is(err, ErrRecoveryDenied), errors.Is(err, ErrRequalificationDenied),
		errors.Is(err, ErrEnrollmentDenied), errors.Is(err, errs.ErrUnauthorized):
		writeControlError(w, http.StatusForbidden, "denied", err.Error())
	case errors.Is(err, errs.ErrInvalidArgument), errors.Is(err, errs.ErrUnsupportedSerializationVersion),
		errors.Is(err, errs.ErrInvalidSerialization):
		writeControlError(w, http.StatusBadRequest, "invalid_request", err.Error())
	default:
		writeControlError(w, http.StatusInternalServerError, "internal_error", "internal error")
	}
}

func writeNotConfigured(w http.ResponseWriter) {
	writeControlError(w, http.StatusNotImplemented, "not_configured", "required fleet service is not configured on this control plane")
}

// readControlJSON membaca satu dokumen JSON dengan field tak dikenal
// ditolak. Kegagalan menulis respons 400 dan mengembalikan false.
// Isi badan tidak pernah diecho ke pesan error.
func readControlJSON(w http.ResponseWriter, r *http.Request, dst any) bool {
	decoder := json.NewDecoder(r.Body)
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(dst); err != nil {
		var maxErr *http.MaxBytesError
		if errors.As(err, &maxErr) {
			writeControlError(w, http.StatusRequestEntityTooLarge, "request_entity_too_large", "request body exceeds size limit")
			return false
		}
		writeControlError(w, http.StatusBadRequest, "invalid_request", "malformed JSON body")
		return false
	}
	var extra any
	if err := decoder.Decode(&extra); err != io.EOF {
		writeControlError(w, http.StatusBadRequest, "invalid_request", "trailing data after JSON body")
		return false
	}
	return true
}

func parseControlTime(value string) (time.Time, error) {
	if value == "" {
		return time.Time{}, fmt.Errorf("%w: empty time", errs.ErrInvalidArgument)
	}
	return time.Parse(time.RFC3339, value)
}

func (cp *ControlPlane) handleHealth(w http.ResponseWriter, r *http.Request) {
	writeControlJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

// Diagnostics adalah hitungan ringkas control plane tanpa isi
// sensitif: generation desired, jumlah enrollment, karantina aktif,
// deployment per grup yang dikenal desired, dan rollout aktif.
type Diagnostics struct {
	GeneratedAt       time.Time `json:"generated_at"`
	DesiredGeneration uint64    `json:"desired_generation"`
	Enrollments       int       `json:"enrollments"`
	QuarantinedActive int       `json:"quarantined_active"`
	Deployments       int       `json:"deployments"`
	Groups            int       `json:"groups"`
}

func (cp *ControlPlane) handleDiagnostics(w http.ResponseWriter, r *http.Request) {
	diag := Diagnostics{GeneratedAt: cp.now()}
	if desired, ok := cp.Store.Desired(); ok {
		diag.DesiredGeneration = desired.Generation
		diag.Groups = len(desired.Groups)
		if cp.Deployments != nil {
			for _, group := range desired.Groups {
				diag.Deployments += len(cp.Deployments.History(desired.ClusterID, group.GroupID))
			}
		}
	}
	if cp.Enrollments != nil {
		diag.Enrollments = cp.Enrollments.EnrollmentCount()
	}
	if ledger := cp.ledger(); ledger != nil {
		diag.QuarantinedActive = len(ledger.ActiveList())
	}
	writeControlJSON(w, http.StatusOK, diag)
}

func (cp *ControlPlane) handleGetDesired(w http.ResponseWriter, r *http.Request) {
	clusterID := r.PathValue("clusterID")
	desired, ok := cp.Store.Desired()
	if !ok {
		writeControlError(w, http.StatusNotFound, "not_found", "no desired state stored")
		return
	}
	if desired.ClusterID != clusterID {
		writeControlError(w, http.StatusNotFound, "not_found", "desired state is for a different cluster")
		return
	}
	writeControlJSON(w, http.StatusOK, desired)
}

func (cp *ControlPlane) handlePutDesired(w http.ResponseWriter, r *http.Request) {
	var desired DesiredState
	if !readControlJSON(w, r, &desired) {
		return
	}
	if desired.ClusterID != r.PathValue("clusterID") {
		writeControlError(w, http.StatusBadRequest, "invalid_request", "body cluster does not match path cluster")
		return
	}
	stored, err := cp.Store.PutDesired(r.Context(), desired)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	writeControlJSON(w, http.StatusOK, stored)
}
