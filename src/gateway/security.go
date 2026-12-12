package gateway

import (
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"fmt"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// ErrClientUnauthorized berarti kredensial klien tidak cocok dengan key
// terdaftar mana pun (atau key di luar jendela validnya).
var ErrClientUnauthorized = errors.New("gotorch: gateway client unauthorized")

// Scope adalah izin per-operasi yang diberikan API key klien.
type Scope string

const (
	ScopeModelsRead       Scope = "models:read"
	ScopeChatCreate       Scope = "chat:create"
	ScopeEmbeddingsCreate Scope = "embeddings:create"
	ScopeDiagnosticsRead  Scope = "diagnostics:read"
	// ScopeDiagnosticsProfile mengizinkan pengambilan profil runtime
	// mahal (CPU/heap) melalui endpoint diagnostik khusus.
	ScopeDiagnosticsProfile Scope = "diagnostics:profile"
)

// AllScopes adalah daftar semua scope yang dikenal.
func AllScopes() []Scope {
	return []Scope{ScopeModelsRead, ScopeChatCreate, ScopeEmbeddingsCreate, ScopeDiagnosticsRead, ScopeDiagnosticsProfile}
}

// ClientIdentity adalah identitas klien terautentikasi: tenant pemilik
// key dan scopes yang diberikan. Secret tidak pernah disimpan di sini.
type ClientIdentity struct {
	TenantID string
	KeyID    string
	Scopes   []Scope
}

// HasScope melaporkan apakah identitas memiliki scope tertentu.
func (id ClientIdentity) HasScope(scope Scope) bool {
	for _, s := range id.Scopes {
		if s == scope {
			return true
		}
	}
	return false
}

// quotaKey adalah kunci bucket kuota: tenant bila ada, selain itu ID key.
func (id ClientIdentity) quotaKey() string {
	if id.TenantID != "" {
		return id.TenantID
	}
	return "key:" + id.KeyID
}

// ClientAuthenticator memverifikasi API key klien yang dipresentasikan
// (isi header Authorization: Bearer …).
type ClientAuthenticator interface {
	Authenticate(ctx context.Context, presentedKey string) (ClientIdentity, error)
}

// ClientKey adalah satu key API terdaftar dalam bentuk hash. Secret asli
// tidak pernah disimpan authenticator; sediakan lewat HashClientKey
// saat provisioning aplikasi. PreviousHash mendukung rotasi: key lama
// tetap valid sampai PreviousValidUntil (jendela overlap rotasi).
type ClientKey struct {
	ID                 string
	CurrentHash        []byte
	PreviousHash       []byte
	PreviousValidUntil time.Time
	TenantID           string
	Scopes             []Scope
	NotBefore          time.Time // nol berarti tidak ada batas awal
	ExpiresAt          time.Time // nol berarti tidak pernah kedaluwarsa
}

// HashClientKey menghitung hash penyimpanan sebuah secret API key.
func HashClientKey(secret string) []byte {
	sum := sha256.Sum256([]byte(secret))
	return sum[:]
}

// StaticClientAuthenticator adalah ClientAuthenticator berbasis daftar
// key statis untuk deployment lokal/single-host. Perbandingan memakai
// hash dengan waktu-konstan atas semua key terdaftar.
type StaticClientAuthenticator struct {
	Keys []ClientKey
	Now  func() time.Time
}

func (a StaticClientAuthenticator) now() time.Time {
	if a.Now != nil {
		return a.Now()
	}
	return time.Now()
}

// Authenticate memeriksa presentedKey terhadap semua key terdaftar.
func (a StaticClientAuthenticator) Authenticate(_ context.Context, presentedKey string) (ClientIdentity, error) {
	if strings.TrimSpace(presentedKey) == "" {
		return ClientIdentity{}, fmt.Errorf("%w: missing client credential", ErrClientUnauthorized)
	}
	presentedHash := HashClientKey(presentedKey)
	now := a.now()
	var matched *ClientKey
	for i := range a.Keys {
		key := &a.Keys[i]
		currentOK := len(key.CurrentHash) == sha256.Size &&
			subtle.ConstantTimeCompare(presentedHash, key.CurrentHash) == 1
		previousOK := len(key.PreviousHash) == sha256.Size &&
			!key.PreviousValidUntil.IsZero() && now.Before(key.PreviousValidUntil) &&
			subtle.ConstantTimeCompare(presentedHash, key.PreviousHash) == 1
		if currentOK || previousOK {
			if matched != nil && matched.ID != key.ID {
				// Hash yang sama terdaftar untuk dua identitas berbeda
				// (salah provisioning): fail-closed, bukan last-wins.
				return ClientIdentity{}, fmt.Errorf("%w: client credential is ambiguous", ErrClientUnauthorized)
			}
			matched = key
		}
	}
	if matched == nil {
		return ClientIdentity{}, fmt.Errorf("%w: invalid client credential", ErrClientUnauthorized)
	}
	if !matched.NotBefore.IsZero() && now.Before(matched.NotBefore) {
		return ClientIdentity{}, fmt.Errorf("%w: client key not yet valid", ErrClientUnauthorized)
	}
	if !matched.ExpiresAt.IsZero() && !now.Before(matched.ExpiresAt) {
		return ClientIdentity{}, fmt.Errorf("%w: client key expired", ErrClientUnauthorized)
	}
	return ClientIdentity{
		TenantID: matched.TenantID,
		KeyID:    matched.ID,
		Scopes:   append([]Scope(nil), matched.Scopes...),
	}, nil
}

// TenantQuota membatasi request tenant: laju token bucket dengan
// burst sebagai kapasitas bucket. RatePerSecond nol berarti dimensi
// laju tak terbatas. Burst nol dengan laju positif memakai burst
// turunan dari laju (minimal 1); MaxConcurrent nol berarti dimensi
// konkurensi tak terbatas.
type TenantQuota struct {
	RatePerSecond float64
	Burst         int
	MaxConcurrent int
}

type tenantBucket struct {
	tokens float64
	last   time.Time
	active int
}

// tenantLimiter adalah token bucket per-tenant dengan batas konkurensi.
// Aman untuk pemakaian bersamaan; waktu berasal dari fungsi now yang
// disuntikkan (jam palsu deterministik di test).
type tenantLimiter struct {
	mu       sync.Mutex
	now      func() time.Time
	quotas   map[string]TenantQuota
	fallback TenantQuota
	buckets  map[string]*tenantBucket
}

func newTenantLimiter(quotas map[string]TenantQuota, fallback TenantQuota, now func() time.Time) *tenantLimiter {
	return &tenantLimiter{quotas: quotas, fallback: fallback, buckets: map[string]*tenantBucket{}, now: now}
}

func (l *tenantLimiter) quotaFor(key string) TenantQuota {
	if q, ok := l.quotas[key]; ok {
		return q
	}
	return l.fallback
}

// Acquire mencoba mengambil satu slot request untuk tenant. Mengembalikan
// release (idempoten) dan estimasi durasi retry bila ditolak.
func (l *tenantLimiter) Acquire(key string) (release func(), retryAfter time.Duration, ok bool) {
	quota := l.quotaFor(key)
	burst := quota.Burst
	if burst <= 0 && quota.RatePerSecond > 0 {
		burst = int(quota.RatePerSecond)
		if burst < 1 {
			burst = 1
		}
	}
	if quota.RatePerSecond <= 0 && burst <= 0 && quota.MaxConcurrent <= 0 {
		return func() {}, 0, true
	}
	now := l.now()
	l.mu.Lock()
	defer l.mu.Unlock()
	bucket := l.buckets[key]
	if bucket == nil {
		bucket = &tenantBucket{tokens: float64(burst), last: now}
		l.buckets[key] = bucket
	}
	if quota.RatePerSecond > 0 {
		elapsed := now.Sub(bucket.last).Seconds()
		if elapsed > 0 {
			bucket.tokens += elapsed * quota.RatePerSecond
			if cap := float64(burst); bucket.tokens > cap {
				bucket.tokens = cap
			}
			bucket.last = now
		}
	}
	if quota.MaxConcurrent > 0 && bucket.active >= quota.MaxConcurrent {
		return nil, time.Second, false
	}
	if quota.RatePerSecond > 0 && bucket.tokens < 1 {
		deficit := 1 - bucket.tokens
		retry := time.Duration(deficit / quota.RatePerSecond * float64(time.Second))
		if retry < time.Millisecond {
			retry = time.Millisecond
		}
		return nil, retry, false
	}
	if quota.RatePerSecond > 0 {
		bucket.tokens--
	}
	bucket.active++
	var once sync.Once
	release = func() {
		once.Do(func() {
			l.mu.Lock()
			bucket.active--
			l.mu.Unlock()
		})
	}
	return release, 0, true
}

// AuditEvent adalah event audit terstruktur. Field sengaja hanya berisi
// metadata: tidak ada prompt, dokumen, output, token, atau secret pada
// tipe ini sehingga aman dicatat/di-forward apa adanya.
type AuditEvent struct {
	Time      time.Time `json:"time"`
	RequestID string    `json:"request_id,omitempty"`
	TenantID  string    `json:"tenant_id,omitempty"`
	KeyID     string    `json:"key_id,omitempty"`
	WorkerID  string    `json:"worker_id,omitempty"`
	Action    string    `json:"action"`
	ModelID   string    `json:"model_id,omitempty"`
	Outcome   string    `json:"outcome"` // ok | denied | error
}

// AuditSink menerima event audit. Implementasi aplikasi memutuskan
// tujuan (log terstruktur, metrics, dsb); gateway tidak menulis ke mana pun.
type AuditSink func(AuditEvent)

// ServerTLSConfig membangun *tls.Config server dari file sertifikat.
// MinVersion TLS 1.2. Bila clientCAFile diisi, klien wajib sertifikat
// yang diverifikasi terhadap CA tersebut (mTLS RequireAndVerifyClientCert).
func ServerTLSConfig(certFile, keyFile, clientCAFile string) (*tls.Config, error) {
	if certFile == "" || keyFile == "" {
		return nil, fmt.Errorf("%w: TLS cert and key files are required", errs.ErrInvalidArgument)
	}
	cert, err := tls.LoadX509KeyPair(certFile, keyFile)
	if err != nil {
		return nil, fmt.Errorf("load server key pair: %w", err)
	}
	cfg := &tls.Config{
		Certificates: []tls.Certificate{cert},
		MinVersion:   tls.VersionTLS12,
	}
	if clientCAFile != "" {
		pool, err := loadCertPool(clientCAFile)
		if err != nil {
			return nil, err
		}
		cfg.ClientAuth = tls.RequireAndVerifyClientCert
		cfg.ClientCAs = pool
	}
	return cfg, nil
}

// ClientTLSConfig membangun *tls.Config klien untuk executor worker:
// memuat CA server bila diberikan, dan sertifikat klien (mTLS) bila
// cert+key diberikan.
func ClientTLSConfig(certFile, keyFile, caFile string) (*tls.Config, error) {
	cfg := &tls.Config{MinVersion: tls.VersionTLS12}
	if caFile != "" {
		pool, err := loadCertPool(caFile)
		if err != nil {
			return nil, err
		}
		cfg.RootCAs = pool
	}
	if certFile != "" || keyFile != "" {
		if certFile == "" || keyFile == "" {
			return nil, fmt.Errorf("%w: mTLS cert and key files must both be set", errs.ErrInvalidArgument)
		}
		cert, err := tls.LoadX509KeyPair(certFile, keyFile)
		if err != nil {
			return nil, fmt.Errorf("load client key pair: %w", err)
		}
		cfg.Certificates = []tls.Certificate{cert}
	}
	return cfg, nil
}

func loadCertPool(path string) (*x509.CertPool, error) {
	pem, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read CA file: %w", err)
	}
	pool := x509.NewCertPool()
	if !pool.AppendCertsFromPEM(pem) {
		return nil, fmt.Errorf("%w: CA file %q contains no certificates", errs.ErrInvalidArgument, path)
	}
	return pool, nil
}
