package credential

import (
	"context"
	"time"

	"github.com/adhitiad/gotorch/src/identity"
)

// Rotate menerbitkan secret baru untuk credential yang ada.
// Secret lama tetap valid selama jendela overlap provider, lalu
// ditolak. Credential yang dicabut atau kedaluwarsa tidak dapat
// dirotasi; terbitkan ulang sebagai gantinya.
func (p *StaticProvider) Rotate(ctx context.Context, credentialID string) (IssuedCredential, error) {
	if err := checkContext(ctx); err != nil {
		return IssuedCredential{}, err
	}
	if err := identity.ValidateID(credentialID, "credential ID", maxIDBytes); err != nil {
		return IssuedCredential{}, err
	}
	secret, err := randomSecret()
	if err != nil {
		return IssuedCredential{}, err
	}
	meta, err := p.rotate(credentialID, secret, p.now())
	if err != nil {
		return IssuedCredential{}, err
	}
	p.emit(ctx, ActionCredentialRotate, meta)
	return IssuedCredential{Credential: meta, secret: secret}, nil
}

// rotate menukar hash secret aktif dan mengembalikan metadata tanpa
// memanggil recorder di bawah p.mu.
func (p *StaticProvider) rotate(credentialID, secret string, now time.Time) (Credential, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	rec, ok := p.records[credentialID]
	if !ok {
		return Credential{}, unauthenticated(ErrCredentialInvalid, "unknown credential")
	}
	if rec.revoked || rec.meta.Revoked {
		return Credential{}, unauthenticated(ErrCredentialRevoked, "credential revoked")
	}
	if rec.meta.Expired(now) {
		return Credential{}, unauthenticated(ErrCredentialExpired, "credential expired")
	}
	rec.previousHash = rec.currentHash
	rec.previousValidUntil = now.Add(p.rotationOverlap)
	rec.currentHash = hashSecret(secret)
	return rec.meta.Clone(), nil
}

// Records mengembalikan snapshot metadata semua credential
// terdaftar tanpa secret atau hash.
func (p *StaticProvider) Records() []Credential {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]Credential, 0, len(p.order))
	for _, id := range p.order {
		out = append(out, p.records[id].meta.Clone())
	}
	return out
}
