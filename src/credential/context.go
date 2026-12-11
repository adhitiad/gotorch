package credential

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

type authenticatedKey struct{}

// WithAuthenticated memvalidasi lalu menyimpan hasil autentikasi ke
// konteks. Boundary yang menerima credential scoped membaca
// hasilnya lewat AuthenticatedFromContext; identity principal yang
// sama juga tersedia lewat identity.PrincipalFromContext bila
// pemanggil menyimpannya secara terpisah.
// cloneAuthenticated menyalin bagian mutable hasil autentikasi
// (principal dan metadata credential) agar penyimpanan/pengambilan
// konteks terisolasi dari mutasi pemanggil.
func cloneAuthenticated(a Authenticated) Authenticated {
	a.Principal = a.Principal.Clone()
	a.Credential = a.Credential.Clone()
	return a
}

func WithAuthenticated(ctx context.Context, a Authenticated) (context.Context, error) {
	if ctx == nil {
		return nil, fmt.Errorf("%w: nil context", errs.ErrInvalidArgument)
	}
	if err := a.Validate(); err != nil {
		return nil, err
	}
	return context.WithValue(ctx, authenticatedKey{}, cloneAuthenticated(a)), nil
}

// AuthenticatedFromContext mengembalikan hasil autentikasi dari
// konteks, atau false bila belum ada.
func AuthenticatedFromContext(ctx context.Context) (Authenticated, bool) {
	if ctx == nil {
		return Authenticated{}, false
	}
	a, ok := ctx.Value(authenticatedKey{}).(Authenticated)
	if !ok {
		return Authenticated{}, false
	}
	return cloneAuthenticated(a), true
}

// RequireAuthenticated mengembalikan hasil autentikasi kontekstual
// tervalidasi atau ErrUnauthenticated.
func RequireAuthenticated(ctx context.Context) (Authenticated, error) {
	a, ok := AuthenticatedFromContext(ctx)
	if !ok {
		return Authenticated{}, fmt.Errorf("%w: %w: authenticated credential is required", ErrCredentialInvalid, errs.ErrUnauthenticated)
	}
	if err := a.Validate(); err != nil {
		return Authenticated{}, fmt.Errorf("%w: %w: authenticated credential is invalid", ErrCredentialInvalid, errs.ErrUnauthenticated)
	}
	return a, nil
}

// WithPrincipalContext menyimpan principal credential ke konteks
// identity sekaligus. Dipakai adapter boundary yang ingin kedua
// bentuk konteks tersedia untuk konsumen hilir.
func WithPrincipalContext(ctx context.Context, a Authenticated) (context.Context, error) {
	ctx, err := WithAuthenticated(ctx, a)
	if err != nil {
		return nil, err
	}
	return identity.WithPrincipal(ctx, a.Principal)
}
