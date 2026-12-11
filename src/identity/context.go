package identity

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// RequestContext adalah konteks identitas untuk satu operasi logis:
// principal terpercaya yang memintanya plus identifier korelasi
// opsional. RequestContext bukan pengganti context.Context; nilai ini
// dibawa di dalam context.Context lewat WithRequestContext.
type RequestContext struct {
	Principal Principal
	RequestID string
	SessionID string
}

// Validate memeriksa principal wajib dan identifier korelasi opsional.
func (rc RequestContext) Validate() error {
	if err := rc.Principal.Validate(); err != nil {
		return err
	}
	if rc.RequestID != "" {
		if err := ValidateID(rc.RequestID, "request ID", MaxIDBytes); err != nil {
			return err
		}
	}
	if rc.SessionID != "" {
		if err := ValidateID(rc.SessionID, "session ID", MaxIDBytes); err != nil {
			return err
		}
	}
	return nil
}

type principalKey struct{}
type requestContextKey struct{}

// WithPrincipal memvalidasi lalu menyimpan principal ke konteks.
// Principal yang tersimpan adalah salinan, sehingga mutasi pemanggil
// sesudahnya tidak mengubah identitas yang sedang berjalan.
func WithPrincipal(ctx context.Context, p Principal) (context.Context, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := p.Validate(); err != nil {
		return nil, err
	}
	return context.WithValue(ctx, principalKey{}, p.Clone()), nil
}

// WithRequestContext memvalidasi lalu menyimpan request context ke
// konteks. Principal di dalamnya juga menjadi principal konteks.
func WithRequestContext(ctx context.Context, rc RequestContext) (context.Context, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := rc.Validate(); err != nil {
		return nil, err
	}
	rc.Principal = rc.Principal.Clone()
	ctx = context.WithValue(ctx, requestContextKey{}, rc)
	return context.WithValue(ctx, principalKey{}, rc.Principal), nil
}

// PrincipalFromContext mengembalikan principal dari konteks. Nilai
// balik kedua false berarti tidak ada principal; pemanggil tidak boleh
// menganggap itu sebagai identitas lokal tepercaya.
func PrincipalFromContext(ctx context.Context) (Principal, bool) {
	if ctx == nil {
		return Principal{}, false
	}
	p, ok := ctx.Value(principalKey{}).(Principal)
	if !ok {
		return Principal{}, false
	}
	// Salinan per pengambilan: mutasi pemanggil atas Roles/Attributes
	// tidak mengotori principal yang tersimpan di konteks untuk
	// pembaca lain (janji isolasi WithPrincipal berlaku dua arah).
	return p.Clone(), true
}

// RequestContextFromContext mengembalikan request context dari
// konteks, atau false bila belum pernah ditetapkan.
func RequestContextFromContext(ctx context.Context) (RequestContext, bool) {
	if ctx == nil {
		return RequestContext{}, false
	}
	rc, ok := ctx.Value(requestContextKey{}).(RequestContext)
	if !ok {
		return RequestContext{}, false
	}
	rc.Principal = rc.Principal.Clone()
	return rc, true
}

// RequirePrincipal mengembalikan principal kontekstual tervalidasi
// atau ErrUnauthenticated. Boundary resource wajib memanggil ini
// sebelum membaca data terproteksi atau mengalokasikan resource mahal.
func RequirePrincipal(ctx context.Context) (Principal, error) {
	p, ok := PrincipalFromContext(ctx)
	if !ok || p.IsZero() {
		return Principal{}, fmt.Errorf("%w: authenticated principal is required", errs.ErrUnauthenticated)
	}
	if err := p.Validate(); err != nil {
		return Principal{}, fmt.Errorf("%w: authenticated principal is invalid", errs.ErrUnauthenticated)
	}
	return p, nil
}

// TenantIDFromContext mengembalikan tenant principal kontekstual.
func TenantIDFromContext(ctx context.Context) (TenantID, bool) {
	p, ok := PrincipalFromContext(ctx)
	if !ok || p.TenantID.IsZero() {
		return "", false
	}
	return p.TenantID, true
}
