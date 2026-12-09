package workflow

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

// workflowTenantScope mengembalikan tenant principal kontekstual
// bila principal terautentikasi hadir di konteks. Tanpa principal,
// workflow berada pada mode lokal tepercaya in-process dan
// perilaku lama tetap berlaku.
func workflowTenantScope(ctx context.Context) (identity.TenantID, bool, error) {
	p, ok := identity.PrincipalFromContext(ctx)
	if !ok {
		return "", false, nil
	}
	if err := p.Validate(); err != nil {
		return "", true, fmt.Errorf("%w: authenticated principal is invalid", errs.ErrUnauthenticated)
	}
	return p.TenantID, true, nil
}

// enforceWorkflowTenant memeriksa tenant argumen terhadap principal
// kontekstual: bila principal hadir, keduanya wajib sama persis.
func enforceWorkflowTenant(ctx context.Context, tenantID string) error {
	tenant, present, err := workflowTenantScope(ctx)
	if err != nil {
		return err
	}
	if !present {
		return nil
	}
	if tenantID != string(tenant) {
		return fmt.Errorf("%w: tenant does not match authenticated principal", errs.ErrTenantMismatch)
	}
	return nil
}
