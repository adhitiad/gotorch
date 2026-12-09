package fleet

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// DesiredSink adalah tujuan penulisan desired state transaksional
// dengan fencing generation penuh (lihat Store.PutDesired).
type DesiredSink interface {
	PutDesired(ctx context.Context, desired DesiredState) (DesiredState, error)
}

// DesiredStore adalah sumber dan tujuan desired state transaksional.
// Store pada store.go memenuhinya; sumber durable aplikasi juga dapat
// memenuhinya dengan semantik fencing generation yang sama.
type DesiredStore interface {
	DesiredSource
	DesiredSink
}

// DeploymentOptions mengontrol DeploymentService.
type DeploymentOptions struct {
	// Manifests, bila diisi, dipakai preflight untuk memastikan
	// setiap revisi model pada manifest deployment dikenal registry.
	Manifests ManifestSource
	// Verifier memverifikasi signature manifest. Wajib untuk manifest
	// bertanda tangan; manifest tak bertanda tangan hanya diterima
	// bila AllowUnsigned diaktifkan.
	Verifier DeploymentSignatureVerifier
	// AllowUnsigned mengizinkan manifest tanpa signature (hanya
	// untuk pemakaian lokal/test eksplisit). Default false.
	AllowUnsigned bool
	// MaxHistoryPerGroup membatasi riwayat deployment yang disimpan
	// per grup. Nol berarti 16.
	MaxHistoryPerGroup int
	// Now adalah jam layanan (default time.Now).
	Now func() time.Time
	// AuditSink menerima event deployment. Sink tidak boleh memanggil
	// balik DeploymentService.
	AuditSink DeploymentAuditSink
}

// DeploymentAuditEvent adalah satu peristiwa audit deployment tanpa
// secret dan tanpa isi manifest penuh.
type DeploymentAuditEvent struct {
	Time       time.Time `json:"time"`
	Action     string    `json:"action"` // fleet.deploy.apply | fleet.deploy.rollback
	ManifestID string    `json:"manifest_id,omitempty"`
	ClusterID  string    `json:"cluster_id,omitempty"`
	GroupID    string    `json:"group_id,omitempty"`
	Generation uint64    `json:"generation,omitempty"`
	Outcome    string    `json:"outcome"` // ok | denied | error
	Reason     string    `json:"reason,omitempty"`
}

// DeploymentAuditSink menerima DeploymentAuditEvent.
type DeploymentAuditSink func(DeploymentAuditEvent)

// DeploymentState adalah state deployment menurut laporan worker:
// pending bila belum semua instance yang diharapkan melaporkan revisi
// deployment, ready bila sudah.
type DeploymentState string

const (
	DeploymentPending DeploymentState = "pending"
	DeploymentReady   DeploymentState = "ready"
)

// Validate memeriksa deployment state adalah nilai tertutup.
func (s DeploymentState) Validate() error {
	switch s {
	case DeploymentPending, DeploymentReady:
		return nil
	default:
		return fmt.Errorf("%w: unknown deployment state %q", errs.ErrInvalidArgument, s)
	}
}

// DeploymentRecord adalah catatan satu deployment yang pernah
// diterapkan ke satu grup. KnownGood terpasang (latch) ketika
// deployment ini pernah mencapai ready; hanya record known-good yang
// boleh menjadi target rollback, dan hanya lewat keputusan eksplisit.
type DeploymentRecord struct {
	SchemaVersion  int       `json:"schema_version"`
	ManifestID     string    `json:"manifest_id"`
	ClusterID      string    `json:"cluster_id"`
	GroupID        string    `json:"group_id"`
	Revision       Revision  `json:"revision"`
	Platform       string    `json:"platform"`
	APIVersion     int       `json:"api_version"`
	Generation     uint64    `json:"generation"`
	SignatureState string    `json:"signature_state"` // verified | unsigned
	AppliedAt      time.Time `json:"applied_at"`
	Superseded     bool      `json:"superseded,omitempty"`
	KnownGood      bool      `json:"known_good,omitempty"`
	RolledBackFrom string    `json:"rolled_back_from,omitempty"`
}

// PreflightInput membawa snapshot capability report worker untuk
// pra-cek rollout. Report di luar cluster/group deployment diabaikan.
type PreflightInput struct {
	Reports []CapabilityReport `json:"reports,omitempty"`
}

type observedRevision struct {
	clusterID  string
	groupID    string
	instanceID string
	revision   Revision
	generation uint64
}

const (
	defaultMaxDeploymentHistory = 16
	maxDeploymentHistoryLimit   = 256
)

// DeploymentService menerapkan deployment manifest secara
// transaksional pada control plane: signature diverifikasi, preflight
// platform/API/resource/model lolos, lalu desired state diperbarui
// (generation+1, fencing penuh dari store) dan record deployment
// dicatat. Kegagalan di langkah mana pun tidak mengubah desired state
// maupun record: tidak ada apply parsial.
//
// Service tidak mengeksekusi rollout ke worker; eksekusi dan drain
// adalah lapisan berikutnya. Service melacak laporan revisi berjalan
// dari worker untuk memutuskan ready vs pending, dengan previous-
// known-good yang selalu tersedia untuk rollback eksplisit.
type DeploymentService struct {
	mu            sync.Mutex
	store         DesiredStore
	manifests     ManifestSource
	verifier      DeploymentSignatureVerifier
	allowUnsigned bool
	maxHistory    int
	now           func() time.Time
	audit         DeploymentAuditSink

	current  map[string]*DeploymentRecord
	history  map[string][]*DeploymentRecord
	observed map[string]observedRevision
}

// NewDeploymentService membuat layanan deployment tervalidasi.
func NewDeploymentService(store DesiredStore, opts DeploymentOptions) (*DeploymentService, error) {
	if store == nil {
		return nil, fmt.Errorf("%w: desired store is required", errs.ErrInvalidArgument)
	}
	limit := opts.MaxHistoryPerGroup
	if limit == 0 {
		limit = defaultMaxDeploymentHistory
	}
	if limit < 0 || limit > maxDeploymentHistoryLimit {
		return nil, fmt.Errorf("%w: max history per group %d outside [1,%d]", errs.ErrInvalidArgument, opts.MaxHistoryPerGroup, maxDeploymentHistoryLimit)
	}
	now := opts.Now
	if now == nil {
		now = time.Now
	}
	return &DeploymentService{
		store: store, manifests: opts.Manifests, verifier: opts.Verifier,
		allowUnsigned: opts.AllowUnsigned, maxHistory: limit, now: now, audit: opts.AuditSink,
		current:  make(map[string]*DeploymentRecord),
		history:  make(map[string][]*DeploymentRecord),
		observed: make(map[string]observedRevision),
	}, nil
}

func (s *DeploymentService) emit(event DeploymentAuditEvent) {
	if s.audit != nil {
		s.audit(event)
	}
}

func deploymentKey(clusterID, groupID string) string {
	return clusterID + "/" + groupID
}

func cloneDeploymentRecord(record *DeploymentRecord) DeploymentRecord {
	out := *record
	out.Revision = cloneRevision(record.Revision)
	return out
}

func (s *DeploymentService) trimHistory(key string) {
	records := s.history[key]
	if len(records) > s.maxHistory {
		s.history[key] = append([]*DeploymentRecord(nil), records[len(records)-s.maxHistory:]...)
	}
}

// preflight mengumpulkan semua alasan penolakan rollout. Error hanya
// untuk kegagalan sumber manifest (infrastruktur).
func (s *DeploymentService) preflight(ctx context.Context, manifest DeploymentManifest, input PreflightInput) ([]string, error) {
	var reasons []string
	if manifest.APIVersion != SupportedDeploymentAPIVersion {
		reasons = append(reasons, fmt.Sprintf("unsupported api version %d (supported %d)", manifest.APIVersion, SupportedDeploymentAPIVersion))
	}
	if s.manifests != nil {
		for _, model := range manifest.Revision.Models {
			foundManifest, found, err := s.manifests.Manifest(ctx, model.ModelID, model.Revision)
			if err != nil {
				return nil, err
			}
			if !found || foundManifest == nil || foundManifest.Model.Name != model.ModelID || foundManifest.Revision != model.Revision {
				reasons = append(reasons, fmt.Sprintf("model revision %q@%q not found in registry", model.ModelID, model.Revision))
			}
		}
	}
	seenInstances := make(map[string]struct{})
	for _, report := range input.Reports {
		if report.ClusterID != manifest.ClusterID || report.GroupID != manifest.GroupID {
			continue
		}
		if _, dup := seenInstances[report.InstanceID]; dup {
			reasons = append(reasons, fmt.Sprintf("duplicate report for instance %q", report.InstanceID))
			continue
		}
		seenInstances[report.InstanceID] = struct{}{}
		if err := report.Validate(); err != nil {
			reasons = append(reasons, fmt.Sprintf("instance %q invalid report: %v", report.InstanceID, err))
			continue
		}
		if report.Platform != manifest.Platform {
			reasons = append(reasons, fmt.Sprintf("instance %q platform %q does not match deployment platform %q", report.InstanceID, report.Platform, manifest.Platform))
		}
		if manifest.MinRuntimeVersion != "" && compareVersion(report.RuntimeVersion, manifest.MinRuntimeVersion) < 0 {
			reasons = append(reasons, fmt.Sprintf("instance %q runtime %q is below minimum %q", report.InstanceID, report.RuntimeVersion, manifest.MinRuntimeVersion))
		}
		if report.MemoryBytes < manifest.Resources.MinMemoryBytes {
			reasons = append(reasons, fmt.Sprintf("instance %q memory %d is below minimum %d", report.InstanceID, report.MemoryBytes, manifest.Resources.MinMemoryBytes))
		}
		if manifest.Resources.MinContextLimit > 0 && report.ContextLimit < manifest.Resources.MinContextLimit {
			reasons = append(reasons, fmt.Sprintf("instance %q context limit %d is below minimum %d", report.InstanceID, report.ContextLimit, manifest.Resources.MinContextLimit))
		}
	}
	return reasons, nil
}

// Apply memverifikasi dan menerapkan satu deployment manifest secara
// transaksional. Urutan: validasi struktur, signature, keberadaan
// desired+group, preflight, lalu PutDesired generation+1. Hanya bila
// PutDesired berhasil record deployment dicatat dan record sebelumnya
// ditandai superseded; previous-known-good tidak pernah dihapus oleh
// apply (hanya terpotong oleh batas riwayat).
func (s *DeploymentService) Apply(ctx context.Context, manifest DeploymentManifest, preflightInput PreflightInput) (DeploymentRecord, error) {
	if err := checkContext(ctx); err != nil {
		return DeploymentRecord{}, err
	}
	now := s.now()
	deny := func(reason string, err error) (DeploymentRecord, error) {
		s.emit(DeploymentAuditEvent{
			Time: now, Action: "fleet.deploy.apply", ManifestID: manifest.ManifestID,
			ClusterID: manifest.ClusterID, GroupID: manifest.GroupID,
			Outcome: "denied", Reason: reason,
		})
		return DeploymentRecord{}, err
	}
	if err := manifest.Validate(); err != nil {
		return deny("invalid-manifest", err)
	}
	signatureState := "unsigned"
	if manifest.Signature != nil {
		if s.verifier == nil {
			return deny("signature-unverifiable", fmt.Errorf("%w: manifest is signed but no verifier is configured", ErrInvalidDeploymentSignature))
		}
		if err := s.verifier.VerifyDeployment(ctx, manifest); err != nil {
			return deny("signature-invalid", fmt.Errorf("%w: %w", ErrInvalidDeploymentSignature, err))
		}
		signatureState = "verified"
	} else if !s.allowUnsigned {
		return deny("signature-required", fmt.Errorf("%w: unsigned deployment manifest is not accepted", ErrInvalidDeploymentSignature))
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	desired, hasDesired := s.store.Desired()
	if !hasDesired {
		return deny("no-desired-state", fmt.Errorf("%w: deployment requires a desired state", errs.ErrInvalidState))
	}
	if manifest.ClusterID != desired.ClusterID {
		return deny("cluster-mismatch", fmt.Errorf("%w: manifest cluster %q does not match desired cluster %q", ErrClusterMismatch, manifest.ClusterID, desired.ClusterID))
	}
	groupIndex := -1
	for i, group := range desired.Groups {
		if group.GroupID == manifest.GroupID {
			groupIndex = i
			break
		}
	}
	if groupIndex < 0 {
		return deny("group-not-permitted", fmt.Errorf("%w: %w: group %q is not in desired state", ErrEnrollmentDenied, errs.ErrUnauthorized, manifest.GroupID))
	}
	if desired.Generation == ^uint64(0) {
		return deny("generation-overflow", fmt.Errorf("%w: desired generation overflow", errs.ErrInvalidState))
	}
	reasons, err := s.preflight(ctx, manifest, preflightInput)
	if err != nil {
		s.emit(DeploymentAuditEvent{
			Time: now, Action: "fleet.deploy.apply", ManifestID: manifest.ManifestID,
			ClusterID: manifest.ClusterID, GroupID: manifest.GroupID,
			Outcome: "error", Reason: "preflight-source-error",
		})
		return DeploymentRecord{}, err
	}
	if len(reasons) > 0 {
		return deny("preflight-failed", fmt.Errorf("%w: %s", ErrPreflightFailed, strings.Join(reasons, "; ")))
	}

	next := cloneDesired(desired)
	next.Generation++
	next.Groups[groupIndex].Revision = manifest.Revision.normalized()
	stored, err := s.store.PutDesired(ctx, next)
	if err != nil {
		s.emit(DeploymentAuditEvent{
			Time: now, Action: "fleet.deploy.apply", ManifestID: manifest.ManifestID,
			ClusterID: manifest.ClusterID, GroupID: manifest.GroupID,
			Outcome: "error", Reason: "desired-conflict",
		})
		return DeploymentRecord{}, err
	}

	key := deploymentKey(manifest.ClusterID, manifest.GroupID)
	if current, ok := s.current[key]; ok {
		current.Superseded = true
	}
	record := &DeploymentRecord{
		SchemaVersion:  DeploymentSchemaVersion,
		ManifestID:     manifest.ManifestID,
		ClusterID:      manifest.ClusterID,
		GroupID:        manifest.GroupID,
		Revision:       manifest.Revision.normalized(),
		Platform:       manifest.Platform,
		APIVersion:     manifest.APIVersion,
		Generation:     stored.Generation,
		SignatureState: signatureState,
		AppliedAt:      now,
	}
	s.current[key] = record
	s.history[key] = append(s.history[key], record)
	s.trimHistory(key)
	s.emit(DeploymentAuditEvent{
		Time: now, Action: "fleet.deploy.apply", ManifestID: manifest.ManifestID,
		ClusterID: manifest.ClusterID, GroupID: manifest.GroupID, Generation: stored.Generation,
		Outcome: "ok",
	})
	return cloneDeploymentRecord(record), nil
}
