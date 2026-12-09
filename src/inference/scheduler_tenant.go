package inference

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
	"github.com/adhitiad/gotorch/src/quota"
)

// resolveRequestTenant menentukan tenant efektif satu request
// scheduler. Principal terautentikasi di konteks selalu menang:
// RequestMeta.Tenant yang bertentangan ditolak, dan tenant kosong
// diisi dari principal agar namespace idempotency serta kuota tidak
// bergantung pada metadata yang dipasok pemanggil. Tanpa principal,
// mode lokal tepercaya memakai RequestMeta.Tenant apa adanya.
func resolveRequestTenant(ctx context.Context, declared string) (string, error) {
	p, ok := identity.PrincipalFromContext(ctx)
	if !ok {
		return declared, nil
	}
	if err := p.Validate(); err != nil {
		return "", fmt.Errorf("%w: authenticated principal is invalid", errs.ErrUnauthenticated)
	}
	if p.TenantID.IsZero() {
		return declared, nil
	}
	tenant := string(p.TenantID)
	if declared != "" && declared != tenant {
		return "", fmt.Errorf("%w: request tenant does not match authenticated principal", errs.ErrTenantMismatch)
	}
	return tenant, nil
}

// idempotencyScopeKey menamespacekan kunci idempotency scheduler
// per tenant (T22.4): kunci yang sama dari tenant berbeda tidak
// pernah berbagi hasil. Tenant kosong mempertahankan kunci mentah
// untuk pemakaian lokal tanpa tenant.
func idempotencyScopeKey(meta RequestMeta) string {
	if meta.IdempotencyKey == "" {
		return ""
	}
	return meta.Tenant + "\x00" + meta.IdempotencyKey
}

// quotaCostsFor memetakan estimasi biaya request ke dimensi kuota
// tenant. Concurrency selalu 1; token/KV/memory hanya bila biaya
// estimasi positif.
func quotaCostsFor(meta RequestMeta) map[quota.Dimension]int64 {
	costs := map[quota.Dimension]int64{
		quota.DimensionRequests:    1,
		quota.DimensionConcurrency: 1,
	}
	if meta.Cost.TotalTokens > 0 {
		costs[quota.DimensionTokens] = int64(meta.Cost.TotalTokens)
	}
	if meta.Cost.KVBytes > 0 {
		costs[quota.DimensionKVCacheBytes] = meta.Cost.KVBytes
	}
	if meta.Cost.MemoryBytes > 0 {
		costs[quota.DimensionMemoryBytes] = meta.Cost.MemoryBytes
	}
	return costs
}
