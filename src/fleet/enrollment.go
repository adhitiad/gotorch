package fleet

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"sort"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/credential"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

type enrollmentRequestRecord struct {
	fingerprint string
	instanceKey string
}

// EnrollmentService adalah layanan enrollment in-memory per-proses.
// Ia menukar secret bootstrap sekali pakai yang terscoped menjadi
// credential worker ber-TTL lewat credential.Manager (TASK_22), dan
// hanya untuk group yang ada pada desired state saat ini.
//
// Batasan yang disengaja pada tahap ini: layanan tidak membuka
// jaringan dan tidak memverifikasi sertifikat transport. Autentikasi
// peer transport (mis. mTLS) adalah milik lapisan aplikasi/gateway;
// layanan ini menerima secret yang sudah tiba lewat jalur tersebut.
// Penyimpanan record juga in-memory: durable enrollment store adalah
// pekerjaan lapisan atas.
type EnrollmentService struct {
	mu             sync.RWMutex
	credentials    credential.Manager
	desired        DesiredSource
	trustDomains   map[string]identity.TenantID
	workerTTL      time.Duration
	maxEnrollments int
	now            func() time.Time
	audit          EnrollmentAuditSink

	byInstance   map[string]*EnrollmentRecord
	byCredential map[string]string
	requests     map[string]enrollmentRequestRecord
}

// NewEnrollmentService membuat layanan enrollment tervalidasi. Manager
// dan DesiredSource wajib non-nil; TrustDomains wajib berisi pemetaan
// eksplisit trust domain ke tenant.
func NewEnrollmentService(manager credential.Manager, desired DesiredSource, opts EnrollmentOptions) (*EnrollmentService, error) {
	if manager == nil {
		return nil, fmt.Errorf("%w: %w: credential manager is required", ErrEnrollmentDenied, errs.ErrInvalidArgument)
	}
	if desired == nil {
		return nil, fmt.Errorf("%w: %w: desired source is required", ErrEnrollmentDenied, errs.ErrInvalidArgument)
	}
	if len(opts.TrustDomains) == 0 {
		return nil, fmt.Errorf("%w: trust domains must not be empty", errs.ErrInvalidArgument)
	}
	if len(opts.TrustDomains) > maxTrustDomains {
		return nil, fmt.Errorf("%w: trust domains %d exceeds limit %d", errs.ErrInvalidArgument, len(opts.TrustDomains), maxTrustDomains)
	}
	trustDomains := make(map[string]identity.TenantID, len(opts.TrustDomains))
	for domain, tenant := range opts.TrustDomains {
		if !validTrustDomain(domain) {
			return nil, fmt.Errorf("%w: invalid trust domain %q", errs.ErrInvalidArgument, domain)
		}
		if err := tenant.Validate(); err != nil {
			return nil, err
		}
		trustDomains[domain] = tenant
	}
	ttl := opts.WorkerTTL
	if ttl == 0 {
		ttl = defaultWorkerCredentialTTL
	}
	if ttl < 0 || ttl > maxWorkerCredentialTTL {
		return nil, fmt.Errorf("%w: worker credential ttl %v outside (0,%v]", errs.ErrInvalidArgument, opts.WorkerTTL, maxWorkerCredentialTTL)
	}
	limit := opts.MaxEnrollments
	if limit == 0 {
		limit = defaultMaxEnrollments
	}
	if limit < 0 || limit > maxEnrollmentsLimit {
		return nil, fmt.Errorf("%w: max enrollments %d outside [1,%d]", errs.ErrInvalidArgument, opts.MaxEnrollments, maxEnrollmentsLimit)
	}
	now := opts.Now
	if now == nil {
		now = time.Now
	}
	return &EnrollmentService{
		credentials: manager, desired: desired, trustDomains: trustDomains,
		workerTTL: ttl, maxEnrollments: limit, now: now, audit: opts.AuditSink,
		byInstance:   make(map[string]*EnrollmentRecord),
		byCredential: make(map[string]string),
		requests:     make(map[string]enrollmentRequestRecord),
	}, nil
}

func (s *EnrollmentService) emit(event EnrollmentAuditEvent) {
	if s.audit != nil {
		s.audit(event)
	}
}

func enrollmentKey(clusterID, groupID, instanceID string) string {
	return clusterID + "/" + groupID + "/" + instanceID
}

// requestFingerprint menghitung digest atas konfigurasi kanonis dan
// hash secret yang disajikan. Preimage tidak pernah disimpan; digest
// memungkinkan deteksi requestID yang dipakai ulang dengan isi berbeda
// tanpa menyimpan secret.
func requestFingerprint(config BootstrapConfig, presentedSecret string) string {
	secretHash := sha256.Sum256([]byte(presentedSecret))
	payload := struct {
		Config     BootstrapConfig `json:"config"`
		SecretHash string          `json:"secret_hash"`
	}{Config: config, SecretHash: hex.EncodeToString(secretHash[:])}
	raw, err := json.Marshal(payload)
	if err != nil {
		return ""
	}
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

// Enroll menukar secret bootstrap yang disajikan menjadi credential
// worker, bila semua syarat berikut lolos:
//
//   - konfigurasi bootstrap valid dan requestID sah;
//   - desired state ada, cluster cocok, ExpectedGeneration (bila
//     diisi) sama dengan generation desired saat ini, dan group
//     termasuk group yang diinginkan;
//   - trust domain terpetakan eksplisit ke tenant, dan principal dari
//     secret bootstrap adalah service credential milik tenant itu
//     dengan WorkerID sama dengan InstanceID dan action fleet:enroll;
//   - secret bukan secret lama hasil rotasi (ViaPreviousSecret
//     ditolak: secret bootstrap harus secret aktif);
//   - instance belum memiliki enrollment aktif yang belum kedaluwarsa.
//
// Idempotensi: requestID yang sama dengan isi sama mengembalikan
// record enrollment tanpa secret baru. requestID yang sama dengan isi
// berbeda ditolak ErrRequestConflict. Instance yang sudah terdaftar
// aktif ditolak ErrAlreadyEnrolled untuk request baru; enrollment baru
// hanya dibuka setelah pencabutan atau kedaluwarsa record sebelumnya.
func (s *EnrollmentService) Enroll(ctx context.Context, config BootstrapConfig, requestID, presentedSecret string) (EnrollmentResult, error) {
	if err := checkContext(ctx); err != nil {
		return EnrollmentResult{}, err
	}
	now := s.now()
	deny := func(reason string, err error) (EnrollmentResult, error) {
		s.emit(EnrollmentAuditEvent{
			Time: now, Action: "fleet.enroll", RequestID: requestID,
			ClusterID: config.ClusterID, GroupID: config.GroupID, InstanceID: config.InstanceID,
			TrustDomain: config.TrustDomain, Outcome: "denied", Reason: reason,
		})
		return EnrollmentResult{}, err
	}
	if !validID(requestID) {
		return deny("invalid-request", fmt.Errorf("%w: invalid enrollment request id %q", errs.ErrInvalidArgument, requestID))
	}
	if err := config.Validate(); err != nil {
		return deny("invalid-config", err)
	}
	fingerprint := requestFingerprint(config, presentedSecret)
	key := enrollmentKey(config.ClusterID, config.GroupID, config.InstanceID)

	// Seluruh keputusan enrollment dimutasi di bawah lock tulis agar
	// dua enrollment konkuren untuk instance yang sama tidak dapat
	// sama-sama menerbitkan credential. Enrollment adalah operasi
	// control-plane yang jarang; menahan lock selama panggilan
	// provider yang berumur pendek dapat diterima dan didokumentasikan.
	s.mu.Lock()
	defer s.mu.Unlock()

	if previous, ok := s.requests[requestID]; ok {
		if previous.fingerprint != fingerprint {
			return deny("request-conflict", fmt.Errorf("%w: request id %q reused with different content", ErrRequestConflict, requestID))
		}
		record := s.byInstance[previous.instanceKey]
		if record == nil {
			return deny("request-conflict", fmt.Errorf("%w: request id %q has no enrollment record", ErrRequestConflict, requestID))
		}
		if record.Revoked {
			return deny("revoked", fmt.Errorf("%w: instance %q enrollment was revoked", ErrEnrollmentRevoked, record.InstanceID))
		}
		// Replay idempoten tidak melewati autentikasi: secret bootstrap
		// yang sudah dirotasi/dicabut provider, binding yang berubah,
		// trust domain yang dicabut, atau record kedaluwarsa harus tetap
		// ditolak persis seperti enrollment baru.
		auth, err := s.credentials.Authenticate(ctx, presentedSecret)
		if err != nil {
			return deny("unauthenticated", fmt.Errorf("%w: %w", ErrEnrollmentDenied, err))
		}
		if auth.ViaPreviousSecret {
			return deny("stale-secret", fmt.Errorf("%w: %w: rotated-out bootstrap secret is not accepted", ErrEnrollmentDenied, errs.ErrUnauthorized))
		}
		if err := auth.Validate(); err != nil {
			return deny("binding", fmt.Errorf("%w: %w", ErrEnrollmentDenied, err))
		}
		tenant, trustOK := s.trustDomains[record.TrustDomain]
		if !trustOK {
			return deny("unknown-trust-domain", fmt.Errorf("%w: %w: trust domain %q is not permitted", ErrEnrollmentDenied, errs.ErrUnauthorized, record.TrustDomain))
		}
		cred := auth.Credential
		if cred.Kind != credential.KindService || cred.WorkerID != config.InstanceID ||
			cred.TenantID != tenant || !cred.AllowsAction(ActionFleetEnroll) {
			return deny("binding", fmt.Errorf("%w: %w: bootstrap credential is not bound to this instance, tenant, and enroll action", ErrEnrollmentDenied, errs.ErrUnauthorized))
		}
		if !record.ExpiresAt.IsZero() && !now.Before(record.ExpiresAt) {
			return deny("expired", fmt.Errorf("%w: enrollment %q expired", ErrEnrollmentDenied, record.InstanceID))
		}
		s.emit(EnrollmentAuditEvent{
			Time: now, Action: "fleet.enroll", RequestID: requestID,
			ClusterID: record.ClusterID, GroupID: record.GroupID, InstanceID: record.InstanceID,
			TrustDomain: record.TrustDomain, TenantID: string(record.TenantID), CredentialID: record.CredentialID,
			Outcome: "ok", Reason: "idempotent-replay",
		})
		return EnrollmentResult{Record: *record, AlreadyEnrolled: true}, nil
	}

	desired, hasDesired := s.desired.Desired()
	if !hasDesired {
		return deny("no-desired-state", fmt.Errorf("%w: enrollment requires a desired state", ErrEnrollmentDenied))
	}
	if config.ClusterID != desired.ClusterID {
		return deny("cluster-mismatch", fmt.Errorf("%w: %w: config cluster %q does not match desired cluster %q", ErrEnrollmentDenied, ErrClusterMismatch, config.ClusterID, desired.ClusterID))
	}
	if config.ExpectedGeneration != 0 && config.ExpectedGeneration != desired.Generation {
		return deny("stale", fmt.Errorf("%w: expected generation %d does not match desired generation %d", ErrStaleState, config.ExpectedGeneration, desired.Generation))
	}
	permitted := false
	for _, group := range desired.Groups {
		if group.GroupID == config.GroupID {
			permitted = true
			break
		}
	}
	if !permitted {
		return deny("group-not-permitted", fmt.Errorf("%w: %w: group %q is not in desired state", ErrEnrollmentDenied, errs.ErrUnauthorized, config.GroupID))
	}
	tenant, trustOK := s.trustDomains[config.TrustDomain]
	if !trustOK {
		return deny("unknown-trust-domain", fmt.Errorf("%w: %w: trust domain %q is not permitted", ErrEnrollmentDenied, errs.ErrUnauthorized, config.TrustDomain))
	}
	if existing, ok := s.byInstance[key]; ok && !existing.Revoked &&
		(existing.ExpiresAt.IsZero() || now.Before(existing.ExpiresAt)) {
		return deny("duplicate", fmt.Errorf("%w: instance %q in group %q", ErrAlreadyEnrolled, config.InstanceID, config.GroupID))
	}
	if _, ok := s.byInstance[key]; !ok && len(s.byInstance) >= s.maxEnrollments {
		return deny("error", fmt.Errorf("%w: enrollments reach limit %d", errs.ErrResourceExhausted, s.maxEnrollments))
	}

	auth, err := s.credentials.Authenticate(ctx, presentedSecret)
	if err != nil {
		return deny("unauthenticated", fmt.Errorf("%w: %w", ErrEnrollmentDenied, err))
	}
	if auth.ViaPreviousSecret {
		return deny("stale-secret", fmt.Errorf("%w: %w: rotated-out bootstrap secret is not accepted", ErrEnrollmentDenied, errs.ErrUnauthenticated))
	}
	if err := auth.Validate(); err != nil {
		return deny("binding", fmt.Errorf("%w: %w", ErrEnrollmentDenied, err))
	}
	cred := auth.Credential
	if cred.Kind != credential.KindService || cred.WorkerID != config.InstanceID ||
		cred.TenantID != tenant || !cred.AllowsAction(ActionFleetEnroll) {
		return deny("binding", fmt.Errorf("%w: %w: bootstrap credential is not bound to this instance, tenant, and enroll action", ErrEnrollmentDenied, errs.ErrUnauthorized))
	}

	issued, err := s.credentials.Issue(ctx, credential.IssueRequest{
		TenantID:  tenant,
		SubjectID: config.InstanceID,
		Kind:      credential.KindService,
		WorkerID:  config.InstanceID,
		Actions:   []authz.Action{ActionFleetReport},
		TTL:       s.workerTTL,
	})
	if err != nil {
		s.emit(EnrollmentAuditEvent{
			Time: now, Action: "fleet.enroll", RequestID: requestID,
			ClusterID: config.ClusterID, GroupID: config.GroupID, InstanceID: config.InstanceID,
			TrustDomain: config.TrustDomain, TenantID: string(tenant), Outcome: "error", Reason: "issue-failed",
		})
		return EnrollmentResult{}, err
	}

	record := &EnrollmentRecord{
		SchemaVersion: SchemaVersion,
		ClusterID:     config.ClusterID,
		GroupID:       config.GroupID,
		InstanceID:    config.InstanceID,
		TrustDomain:   config.TrustDomain,
		TenantID:      tenant,
		CredentialID:  issued.Credential.ID,
		Generation:    desired.Generation,
		EnrolledAt:    now,
		ExpiresAt:     issued.Credential.ExpiresAt,
	}
	if old, replaced := s.byInstance[key]; replaced && old.CredentialID != record.CredentialID {
		delete(s.byCredential, old.CredentialID)
		// Request episode lama tidak boleh replay ke record baru.
		s.deleteRequestsForInstanceLocked(key)
	}
	s.byInstance[key] = record
	s.byCredential[record.CredentialID] = key
	s.requests[requestID] = enrollmentRequestRecord{fingerprint: fingerprint, instanceKey: key}

	s.emit(EnrollmentAuditEvent{
		Time: now, Action: "fleet.enroll", RequestID: requestID,
		ClusterID: record.ClusterID, GroupID: record.GroupID, InstanceID: record.InstanceID,
		TrustDomain: record.TrustDomain, TenantID: string(record.TenantID), CredentialID: record.CredentialID,
		Outcome: "ok",
	})
	return EnrollmentResult{Record: *record, Issued: issued}, nil
}

// deleteRequestsForInstanceLocked menghapus semua jejak idempotency
// satu instance. Dipanggil dengan s.mu terpegang saat record-nya
// dicabut atau diganti, agar replay request lama tidak dapat
// mengembalikan record episode lain dan map requests terbatas pada
// enrollment yang masih hidup. Pemanggil memegang s.mu.
func (s *EnrollmentService) deleteRequestsForInstanceLocked(key string) {
	for requestID, recorded := range s.requests {
		if recorded.instanceKey == key {
			delete(s.requests, requestID)
		}
	}
}

// Enrollment mengembalikan salinan record satu instance.
func (s *EnrollmentService) Enrollment(clusterID, groupID, instanceID string) (EnrollmentRecord, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	record, ok := s.byInstance[enrollmentKey(clusterID, groupID, instanceID)]
	if !ok {
		return EnrollmentRecord{}, false
	}
	return *record, true
}

// ListEnrollments mengembalikan semua record enrollment terurut
// per (cluster, group, instance), sebagai salinan.
func (s *EnrollmentService) ListEnrollments() []EnrollmentRecord {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]EnrollmentRecord, 0, len(s.byInstance))
	for _, record := range s.byInstance {
		out = append(out, *record)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].ClusterID != out[j].ClusterID {
			return out[i].ClusterID < out[j].ClusterID
		}
		if out[i].GroupID != out[j].GroupID {
			return out[i].GroupID < out[j].GroupID
		}
		return out[i].InstanceID < out[j].InstanceID
	})
	return out
}

// EnrollmentCount mengembalikan jumlah record enrollment tersimpan
// (termasuk yang dicabut/kedaluwarsa, yang masih menempati slot batas).
func (s *EnrollmentService) EnrollmentCount() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.byInstance)
}
