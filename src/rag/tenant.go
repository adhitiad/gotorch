package rag

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

// tenantScopeForContext mengembalikan tenant principal kontekstual
// bila principal terautentikasi hadir. Tanpa principal, pemanggil
// berada pada mode lokal tepercaya in-process dan perilaku lama
// (termasuk tenant kosong sebagai wildcard pada store) tetap
// berlaku; penegakan penuh berlaku begitu principal hadir.
func tenantScopeForContext(ctx context.Context) (identity.TenantID, bool, error) {
	p, ok := identity.PrincipalFromContext(ctx)
	if !ok {
		return "", false, nil
	}
	if err := p.Validate(); err != nil {
		return "", true, fmt.Errorf("%w: authenticated principal is invalid", errs.ErrUnauthenticated)
	}
	return p.TenantID, true, nil
}

// enforceTenantArg memeriksa argumen tenant eksplisit terhadap
// principal kontekstual. Bila principal hadir, tenant argumen wajib
// sama persis dengan tenant principal; tenant kosong ditolak.
func enforceTenantArg(ctx context.Context, tenantID string) error {
	tenant, present, err := tenantScopeForContext(ctx)
	if err != nil {
		return err
	}
	if !present {
		return nil
	}
	if identity.TenantID(tenantID) != tenant {
		return fmt.Errorf("%w: tenant scope does not match authenticated principal", errs.ErrTenantMismatch)
	}
	return nil
}

// retrieveTenantScope menyiapkan filter retrieval untuk principal
// kontekstual: filter tenant yang bertentangan ditolak, filter
// tenant_id milik principal disuntikkan bila belum ada. Tanpa
// principal, filter pemanggil diteruskan apa adanya (mode lokal).
func retrieveTenantScope(ctx context.Context, filters map[string]string) (map[string]string, identity.TenantID, bool, error) {
	tenant, present, err := tenantScopeForContext(ctx)
	if err != nil {
		return nil, "", false, err
	}
	if !present {
		return filters, "", false, nil
	}
	if tenant.IsZero() {
		return nil, "", true, fmt.Errorf("%w: authenticated principal has no tenant", errs.ErrTenantMismatch)
	}
	for _, key := range []string{"tenant_id", "tenant"} {
		if value, ok := filters[key]; ok && identity.TenantID(value) != tenant {
			return nil, "", true, fmt.Errorf("%w: retrieval tenant filter does not match authenticated principal", errs.ErrTenantMismatch)
		}
	}
	scoped := make(map[string]string, len(filters)+1)
	for key, value := range filters {
		scoped[key] = value
	}
	scoped["tenant_id"] = string(tenant)
	return scoped, tenant, true, nil
}

// filterHitsByTenant membuang hit yang metadata tenant_id-nya
// bukan milik tenant principal, termasuk hit tanpa tenant_id sama
// sekali (fail-closed): record tanpa metadata tenant tidak dapat
// dibuktikan milik principal, jadi tidak boleh lolos hanya karena
// store mengabaikan filter. Ini defense in depth di belakang filter
// store: store yang mengabaikan filter tidak dapat membocorkan
// hit lintas tenant ke principal.
func filterHitsByTenant(hits []SearchHit, tenant identity.TenantID) []SearchHit {
	out := make([]SearchHit, 0, len(hits))
	for _, hit := range hits {
		hitTenant, ok := hit.Metadata["tenant_id"]
		if !ok || identity.TenantID(hitTenant) != tenant {
			continue
		}
		out = append(out, hit)
	}
	return out
}

// enforceTenantValue memeriksa nilai tenant pemilik resource
// (source/document/revision) terhadap principal kontekstual.
func enforceTenantValue(ctx context.Context, resourceTenant string) error {
	tenant, present, err := tenantScopeForContext(ctx)
	if err != nil {
		return err
	}
	if !present {
		return nil
	}
	if identity.TenantID(resourceTenant) != tenant {
		return fmt.Errorf("%w: resource belongs to another tenant", errs.ErrTenantMismatch)
	}
	return nil
}
