package fleet

import (
	"errors"
	"time"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/credential"
	"github.com/adhitiad/gotorch/src/identity"
)

// Action fleet untuk credential scoped. Bentuknya mengikuti authz.Action
// (resource:verb) dan divalidasi seperti action lain pada saat credential
// diterbitkan provider.
const (
	// ActionFleetEnroll adalah action yang wajib dimiliki secret
	// bootstrap agar boleh ditukar menjadi credential worker.
	ActionFleetEnroll authz.Action = "fleet:enroll"
	// ActionFleetReport adalah satu-satunya action yang diberikan
	// kepada credential worker hasil enrollment pada tahap ini.
	ActionFleetReport authz.Action = "fleet:report"
	// ActionFleetRevoke adalah action operator yang wajib dimiliki
	// secret operator agar boleh mencabut enrollment worker.
	ActionFleetRevoke authz.Action = "fleet:revoke"
)

// Sentinel kegagalan enrollment. Kegagalan autentikasi selalu juga
// membungkus errs.ErrUnauthenticated (lewat error provider) sehingga
// boundary hulu dapat memetakannya tanpa membocorkan penyebab rinci
// ke pemanggil tak tepercaya.
var (
	ErrEnrollmentDenied   = errors.New("gotorch: fleet enrollment denied")
	ErrAlreadyEnrolled    = errors.New("gotorch: fleet worker already enrolled")
	ErrEnrollmentNotFound = errors.New("gotorch: fleet enrollment not found")
	ErrRequestConflict    = errors.New("gotorch: fleet enrollment request conflict")
	ErrEnrollmentRevoked  = errors.New("gotorch: fleet enrollment revoked")
)

const (
	maxTrustDomains            = 64
	maxWorkerCredentialTTL     = 30 * 24 * time.Hour
	defaultWorkerCredentialTTL = 24 * time.Hour
	defaultMaxEnrollments      = 1024
	maxEnrollmentsLimit        = 1 << 20
)

// DesiredSource adalah sumber desired state yang diizinkan untuk
// memeriksa group yang boleh diikuti worker. Store pada store.go
// memenuhinya; aplikasi dapat memasok sumber durable lain dengan
// semantik sama.
type DesiredSource interface {
	Desired() (DesiredState, bool)
}

// EnrollmentOptions mengontrol EnrollmentService.
type EnrollmentOptions struct {
	// TrustDomains memetakan trust domain eksplisit ke tenant yang
	// diizinkan. Wajib diisi (1..64 entri); trust domain di luar peta
	// selalu ditolak.
	TrustDomains map[string]identity.TenantID
	// WorkerTTL adalah umur credential worker hasil enrollment.
	// Nol berarti 24 jam; maksimum 30 hari.
	WorkerTTL time.Duration
	// MaxEnrollments membatasi jumlah record enrollment tersimpan.
	// Nol berarti 1024.
	MaxEnrollments int
	// Now adalah jam layanan (default time.Now). Uji deterministik
	// menyuntikkan jam palsu yang sama untuk provider credential.
	Now func() time.Time
	// AuditSink menerima event enrollment. Sink tidak boleh memanggil
	// kembali EnrollmentService (panggilan dilakukan tanpa memegang
	// lock baca eksternal, tetapi sink yang reentrant akan deadlock
	// pada operasi mutasi yang berjalan).
	AuditSink EnrollmentAuditSink
}

// EnrollmentAuditEvent adalah satu peristiwa audit enrollment. Event
// tidak pernah memuat secret, hash secret, atau isi konfigurasi penuh;
// hanya identitas, hasil, dan kategori alasan dari himpunan tertutup.
type EnrollmentAuditEvent struct {
	Time         time.Time `json:"time"`
	Action       string    `json:"action"` // fleet.enroll | fleet.rotate | fleet.revoke
	RequestID    string    `json:"request_id,omitempty"`
	ClusterID    string    `json:"cluster_id,omitempty"`
	GroupID      string    `json:"group_id,omitempty"`
	InstanceID   string    `json:"instance_id,omitempty"`
	TrustDomain  string    `json:"trust_domain,omitempty"`
	TenantID     string    `json:"tenant_id,omitempty"`
	CredentialID string    `json:"credential_id,omitempty"`
	Outcome      string    `json:"outcome"` // ok | denied | error
	Reason       string    `json:"reason,omitempty"`
}

// EnrollmentAuditSink menerima EnrollmentAuditEvent.
type EnrollmentAuditSink func(EnrollmentAuditEvent)

// EnrollmentRecord adalah catatan enrollment satu instance. Record ini
// aman dicatat dan diserialisasi: ia tidak mengandung secret worker
// maupun secret bootstrap dalam bentuk apa pun.
type EnrollmentRecord struct {
	SchemaVersion int               `json:"schema_version"`
	ClusterID     string            `json:"cluster_id"`
	GroupID       string            `json:"group_id"`
	InstanceID    string            `json:"instance_id"`
	TrustDomain   string            `json:"trust_domain"`
	TenantID      identity.TenantID `json:"tenant_id"`
	CredentialID  string            `json:"credential_id"`
	Generation    uint64            `json:"generation"`
	EnrolledAt    time.Time         `json:"enrolled_at"`
	ExpiresAt     time.Time         `json:"expires_at,omitempty"`
	Revoked       bool              `json:"revoked,omitempty"`
}

// EnrollmentResult adalah hasil enrollment yang berhasil.
type EnrollmentResult struct {
	Record EnrollmentRecord
	// Issued memuat secret worker tepat satu kali, hanya pada
	// enrollment baru. Replay idempoten tidak pernah mengeluarkan
	// secret lagi (fleet tidak menyimpan secret dan tidak dapat
	// memulihkannya); pemanggil wajib menyimpan Issued.Secret()
	// dari respons pertama.
	Issued credential.IssuedCredential
	// AlreadyEnrolled menandai replay idempoten dari request yang sama.
	AlreadyEnrolled bool
}

// WorkerBinding adalah identitas fleet terikat yang terverifikasi dari
// secret worker yang disajikan. Binding hanya diterbitkan oleh
// AuthenticateWorker setelah provider menerima secret DAN record
// enrollment aktif cocok dengannya.
type WorkerBinding struct {
	ClusterID    string            `json:"cluster_id"`
	GroupID      string            `json:"group_id"`
	InstanceID   string            `json:"instance_id"`
	TrustDomain  string            `json:"trust_domain"`
	TenantID     identity.TenantID `json:"tenant_id"`
	CredentialID string            `json:"credential_id"`
	Generation   uint64            `json:"generation"`
	ExpiresAt    time.Time         `json:"expires_at,omitempty"`
}
