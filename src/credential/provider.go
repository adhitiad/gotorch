package credential

import (
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

// Provider memverifikasi secret yang disajikan menjadi identitas
// terautentikasi. Implementasi eksternal (secret manager, database
// credential aplikasi) cukup mengimplementasikan interface ini;
// paket ini tidak bergantung pada vendor mana pun.
type Provider interface {
	Authenticate(ctx context.Context, presentedSecret string) (Authenticated, error)
}

// ProviderFunc menyesuaikan fungsi biasa menjadi Provider.
type ProviderFunc func(ctx context.Context, presentedSecret string) (Authenticated, error)

// Authenticate memanggil fungsi; fungsi nil menghasilkan error.
func (f ProviderFunc) Authenticate(ctx context.Context, presentedSecret string) (Authenticated, error) {
	if f == nil {
		return Authenticated{}, fmt.Errorf("%w: %w: credential provider function is required", ErrCredentialInvalid, errs.ErrUnauthenticated)
	}
	return f(ctx, presentedSecret)
}

// Manager adalah Provider dengan operasi lifecycle credential:
// penerbitan, pencabutan, dan rotasi.
type Manager interface {
	Provider
	Issue(ctx context.Context, req IssueRequest) (IssuedCredential, error)
	Revoke(ctx context.Context, credentialID string) error
	Rotate(ctx context.Context, credentialID string) (IssuedCredential, error)
	RevokeTenant(ctx context.Context, tenant identity.TenantID) (int, error)
}

// Action credential lifecycle untuk audit (T22.6).
const (
	ActionCredentialIssue    authz.Action = "credential:issue"
	ActionCredentialRegister authz.Action = "credential:register"
	ActionCredentialRotate   authz.Action = "credential:rotate"
	ActionCredentialRevoke   authz.Action = "credential:revoke"
)

// EventRecorder menerima peristiwa lifecycle credential untuk
// audit. Implementasi berada di paket audit (src/audit) atau
// adapter aplikasi dan tidak boleh memanggil kembali provider.
type EventRecorder interface {
	RecordCredentialEvent(ctx context.Context, action authz.Action, cred Credential)
}

// IssueRequest meminta credential baru dari Manager.
type IssueRequest struct {
	TenantID     identity.TenantID
	SubjectID    string
	Kind         Kind
	WorkerID     string
	ToolName     string
	Actions      []authz.Action
	SecretScopes []string
	// TTL adalah umur credential dari sekarang menurut jam
	// provider. Nol berarti tanpa kedaluwarsa yang dinyatakan;
	// operator sebaiknya selalu menetapkan TTL untuk token
	// service/tool.
	TTL       time.Duration
	NotBefore time.Time
}

// Config mengonfigurasi StaticProvider.
type Config struct {
	Now func() time.Time
	// RotationOverlap adalah jendela secret lama tetap valid
	// sesudah rotasi. Nol berarti bawaan satu jam.
	RotationOverlap time.Duration
	// Recorder, bila diisi, menerima peristiwa issue/register/
	// rotate/revoke untuk audit.
	Recorder EventRecorder
}

// storedRecord adalah record internal provider; hanya hash secret
// yang disimpan.
type storedRecord struct {
	meta               Credential
	currentHash        []byte
	previousHash       []byte
	previousValidUntil time.Time
	revoked            bool
}

// StaticProvider adalah Provider in-memory untuk satu proses:
// secret disimpan sebagai hash SHA-256, dibandingkan secara
// konstan-waktu atas semua record, dan mendukung rotasi overlap,
// kedaluwarsa, dan pencabutan. Aman untuk pemakaian bersamaan.
type StaticProvider struct {
	mu              sync.Mutex
	now             func() time.Time
	rotationOverlap time.Duration
	recorder        EventRecorder
	records         map[string]*storedRecord
	order           []string
}

// NewStaticProvider membuat provider kosong tervalidasi.
func NewStaticProvider(cfg Config) (*StaticProvider, error) {
	if cfg.RotationOverlap < 0 {
		return nil, fmt.Errorf("%w: credential rotation overlap must not be negative", errs.ErrInvalidArgument)
	}
	now := cfg.Now
	if now == nil {
		now = time.Now
	}
	overlap := cfg.RotationOverlap
	if overlap == 0 {
		overlap = defaultRotationOverlap
	}
	return &StaticProvider{
		now:             now,
		rotationOverlap: overlap,
		recorder:        cfg.Recorder,
		records:         make(map[string]*storedRecord),
	}, nil
}

// Issue menerbitkan credential baru dengan secret acak yang hanya
// dikembalikan satu kali pada IssuedCredential.
func (p *StaticProvider) Issue(ctx context.Context, req IssueRequest) (IssuedCredential, error) {
	if err := checkContext(ctx); err != nil {
		return IssuedCredential{}, err
	}
	if req.TTL < 0 {
		return IssuedCredential{}, fmt.Errorf("%w: credential TTL must not be negative", errs.ErrInvalidArgument)
	}
	now := p.now()
	meta := Credential{
		TenantID:     req.TenantID,
		SubjectID:    req.SubjectID,
		Kind:         req.Kind,
		WorkerID:     req.WorkerID,
		ToolName:     req.ToolName,
		Actions:      append([]authz.Action(nil), req.Actions...),
		SecretScopes: append([]string(nil), req.SecretScopes...),
		NotBefore:    req.NotBefore,
	}
	if req.TTL > 0 {
		meta.ExpiresAt = now.Add(req.TTL)
	}
	id, err := randomID()
	if err != nil {
		return IssuedCredential{}, err
	}
	meta.ID = id
	secret, err := randomSecret()
	if err != nil {
		return IssuedCredential{}, err
	}
	if err := p.insert(meta, secret); err != nil {
		return IssuedCredential{}, err
	}
	p.emit(ctx, ActionCredentialIssue, meta)
	return IssuedCredential{Credential: meta.Clone(), secret: secret}, nil
}

// Register mendaftarkan secret yang dibuat eksternal (hash-nya
// saja yang disimpan). Berguna untuk memigrasi credential dari
// sistem provisioning aplikasi tanpa membagikan secret dengan
// sistem lain.
func (p *StaticProvider) Register(ctx context.Context, meta Credential, secret string) error {
	if err := checkContext(ctx); err != nil {
		return err
	}
	if err := meta.Validate(); err != nil {
		return err
	}
	if meta.Revoked {
		return fmt.Errorf("%w: credential metadata must not start revoked", errs.ErrInvalidArgument)
	}
	if err := validateSecret(secret); err != nil {
		return err
	}
	if err := p.insert(meta, secret); err != nil {
		return err
	}
	p.emit(ctx, ActionCredentialRegister, meta)
	return nil
}

func (p *StaticProvider) insert(meta Credential, secret string) error {
	if err := meta.Validate(); err != nil {
		return err
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if _, exists := p.records[meta.ID]; exists {
		return fmt.Errorf("%w: credential %q already exists", errs.ErrInvalidArgument, meta.ID)
	}
	// Secret tidak boleh dipakai ulang antar-credential: hash yang sama
	// pada dua record membuat autentikasi ambigu (record terakhir yang
	// menang), sehingga pendaftaran kedua ditolak fail-closed.
	newHash := hashSecret(secret)
	for id, rec := range p.records {
		if len(rec.currentHash) == sha256.Size && subtle.ConstantTimeCompare(newHash, rec.currentHash) == 1 {
			return fmt.Errorf("%w: credential secret already registered by %q", errs.ErrInvalidArgument, id)
		}
		if len(rec.previousHash) == sha256.Size && subtle.ConstantTimeCompare(newHash, rec.previousHash) == 1 {
			return fmt.Errorf("%w: credential secret already registered by %q", errs.ErrInvalidArgument, id)
		}
	}
	p.records[meta.ID] = &storedRecord{meta: meta.Clone(), currentHash: newHash}
	p.order = append(p.order, meta.ID)
	return nil
}

func (p *StaticProvider) emit(ctx context.Context, action authz.Action, meta Credential) {
	if p.recorder != nil {
		p.recorder.RecordCredentialEvent(ctx, action, meta.Clone())
	}
}

// Authenticate memverifikasi secret yang disajikan. Urutan
// penolakan: tidak cocok, dicabut, belum berlaku, kedaluwarsa.
// Pesan error tidak pernah memuat secret yang disajikan.
func (p *StaticProvider) Authenticate(ctx context.Context, presentedSecret string) (Authenticated, error) {
	if err := checkContext(ctx); err != nil {
		return Authenticated{}, err
	}
	if strings.TrimSpace(presentedSecret) == "" {
		return Authenticated{}, unauthenticated(ErrCredentialInvalid, "missing credential")
	}
	presentedHash := hashSecret(presentedSecret)
	now := p.now()

	p.mu.Lock()
	defer p.mu.Unlock()
	var matched *storedRecord
	viaPrevious := false
	for _, id := range p.order {
		rec := p.records[id]
		currentOK := len(rec.currentHash) == sha256.Size && subtle.ConstantTimeCompare(presentedHash, rec.currentHash) == 1
		previousOK := len(rec.previousHash) == sha256.Size && !rec.previousValidUntil.IsZero() && now.Before(rec.previousValidUntil) && subtle.ConstantTimeCompare(presentedHash, rec.previousHash) == 1
		if currentOK || previousOK {
			if matched != nil && matched != rec {
				// Defensif fail-closed: dua credential cocok dengan secret
				// yang sama (harusnya dicegah insert) tidak pernah
				// diatribusikan diam-diam ke yang terakhir.
				return Authenticated{}, unauthenticated(ErrCredentialInvalid, "ambiguous credential")
			}
			matched = rec
			viaPrevious = previousOK && !currentOK
		}
	}
	if matched == nil {
		return Authenticated{}, unauthenticated(ErrCredentialInvalid, "invalid credential")
	}
	meta := matched.meta.Clone()
	if matched.revoked || meta.Revoked {
		return Authenticated{}, unauthenticated(ErrCredentialRevoked, "credential revoked")
	}
	if meta.NotYetValid(now) {
		return Authenticated{}, unauthenticated(ErrCredentialNotYetValid, "credential not yet valid")
	}
	if meta.Expired(now) {
		return Authenticated{}, unauthenticated(ErrCredentialExpired, "credential expired")
	}
	return Authenticated{
		Principal:         meta.Principal(),
		Credential:        meta,
		ViaPreviousSecret: viaPrevious,
	}, nil
}

// Revoke mencabut satu credential secara permanen. Secret yang
// dicabut ditolak termasuk secret sebelumnya dalam jendela rotasi.
func (p *StaticProvider) Revoke(ctx context.Context, credentialID string) error {
	if err := checkContext(ctx); err != nil {
		return err
	}
	if err := identity.ValidateID(credentialID, "credential ID", maxIDBytes); err != nil {
		return err
	}
	meta, err := p.revoke(credentialID)
	if err != nil {
		return err
	}
	p.emit(ctx, ActionCredentialRevoke, meta)
	return nil
}

// revoke menandai satu credential dicabut dan mengembalikan snapshot
// metadatanya. Recorder tidak dipanggil di bawah p.mu.
func (p *StaticProvider) revoke(credentialID string) (Credential, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	rec, ok := p.records[credentialID]
	if !ok {
		return Credential{}, unauthenticated(ErrCredentialInvalid, "unknown credential")
	}
	rec.revoked = true
	rec.meta.Revoked = true
	return rec.meta.Clone(), nil
}

// RevokeTenant mencabut semua credential satu tenant yang belum
// dicabut (offboarding, T22.6) dan mengembalikan jumlahnya.
func (p *StaticProvider) RevokeTenant(ctx context.Context, tenant identity.TenantID) (int, error) {
	if err := checkContext(ctx); err != nil {
		return 0, err
	}
	if err := tenant.Validate(); err != nil {
		return 0, err
	}
	revoked := p.revokeTenant(tenant)
	for _, meta := range revoked {
		p.emit(ctx, ActionCredentialRevoke, meta)
	}
	return len(revoked), nil
}

func (p *StaticProvider) revokeTenant(tenant identity.TenantID) []Credential {
	p.mu.Lock()
	defer p.mu.Unlock()
	var revoked []Credential
	for _, id := range p.order {
		rec := p.records[id]
		if rec.meta.TenantID == tenant && !rec.revoked {
			rec.revoked = true
			rec.meta.Revoked = true
			revoked = append(revoked, rec.meta.Clone())
		}
	}
	return revoked
}
