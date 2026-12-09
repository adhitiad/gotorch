package registry_test

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
	"github.com/adhitiad/gotorch/src/registry"
)

func tenantCtx(t *testing.T, tenant string, roles ...identity.Role) context.Context {
	t.Helper()
	p := identity.Principal{
		Kind:       identity.PrincipalClient,
		ID:         "key-1",
		TenantID:   identity.TenantID(tenant),
		Roles:      roles,
		AuthMethod: identity.AuthAPIKey,
	}
	ctx, err := identity.WithPrincipal(context.Background(), p)
	if err != nil {
		t.Fatalf("WithPrincipal: %v", err)
	}
	return ctx
}

func tenantEntry(name, revision string) registry.Entry {
	e := validEntry()
	e.Name = name
	e.Revision = revision
	e.Aliases = []string{name + "-alias"}
	return e
}

func newTenantProvider(t *testing.T) *registry.LocalProvider {
	t.Helper()
	p, err := registry.NewLocalProvider(t.TempDir(), registry.DefaultLimits())
	if err != nil {
		t.Fatalf("NewLocalProvider: %v", err)
	}
	return p
}

func TestTenantOwnedLookupIsolation(t *testing.T) {
	p := newTenantProvider(t)
	ctxA := tenantCtx(t, "tenant-a")
	ctxB := tenantCtx(t, "tenant-b")

	if err := p.Publish(ctxA, tenantEntry("model-a", "rev-a")); err != nil {
		t.Fatalf("Publish A: %v", err)
	}
	if err := p.Publish(context.Background(), tenantEntry("model-shared", "rev-shared")); err != nil {
		t.Fatalf("Publish shared: %v", err)
	}

	got, ok, err := p.Lookup(ctxA, "model-a")
	if err != nil || !ok {
		t.Fatalf("Lookup A oleh pemilik: ok=%v err=%v", ok, err)
	}
	if got.Owner == nil || got.Owner.TenantID != "tenant-a" {
		t.Fatalf("publish dengan principal harus mengisi owner tenant: %+v", got.Owner)
	}

	if _, _, err := p.Lookup(ctxB, "model-a"); !errors.Is(err, errs.ErrTenantMismatch) {
		t.Fatalf("Lookup A oleh tenant lain err=%v, ingin ErrTenantMismatch", err)
	}
	if _, ok, err := p.Lookup(ctxB, "model-shared"); err != nil || !ok {
		t.Fatalf("model tanpa owner harus terlihat semua tenant: ok=%v err=%v", ok, err)
	}
	// Mode lokal tanpa principal tetap kompatibel (pemanggil library tepercaya).
	if _, ok, err := p.Lookup(context.Background(), "model-a"); err != nil || !ok {
		t.Fatalf("mode lokal tanpa principal: ok=%v err=%v", ok, err)
	}
}

func TestResolveAndListFilterByTenant(t *testing.T) {
	p := newTenantProvider(t)
	ctxA := tenantCtx(t, "tenant-a")
	ctxB := tenantCtx(t, "tenant-b")
	if err := p.Publish(ctxA, tenantEntry("model-a", "rev-a")); err != nil {
		t.Fatalf("Publish A: %v", err)
	}
	if err := p.Publish(ctxB, tenantEntry("model-b", "rev-b")); err != nil {
		t.Fatalf("Publish B: %v", err)
	}
	if err := p.Publish(context.Background(), tenantEntry("model-shared", "rev-s")); err != nil {
		t.Fatalf("Publish shared: %v", err)
	}

	if _, _, err := p.Resolve(ctxB, "model-a-alias"); !errors.Is(err, errs.ErrTenantMismatch) {
		t.Fatalf("Resolve alias lintas tenant err=%v, ingin ErrTenantMismatch", err)
	}
	list, err := p.List(ctxB)
	if err != nil {
		t.Fatalf("List B: %v", err)
	}
	seen := map[string]bool{}
	for _, e := range list {
		seen[e.Name] = true
	}
	if seen["model-a"] || !seen["model-b"] || !seen["model-shared"] {
		t.Fatalf("List tenant-b salah filter: %v", seen)
	}
}

func TestPublishPresetOwnerMismatchDenied(t *testing.T) {
	p := newTenantProvider(t)
	entry := tenantEntry("model-x", "rev-x")
	entry.Owner = &identity.ResourceOwner{TenantID: "tenant-b"}
	if err := p.Publish(tenantCtx(t, "tenant-a"), entry); !errors.Is(err, errs.ErrTenantMismatch) {
		t.Fatalf("Publish owner tenant lain err=%v, ingin ErrTenantMismatch", err)
	}
	if _, ok, err := p.Lookup(context.Background(), "model-x"); err == nil && ok {
		t.Fatal("entry yang ditolak tidak boleh tersimpan")
	}
}

func TestRemoveTenantOffboarding(t *testing.T) {
	root := t.TempDir()
	p, err := registry.NewLocalProvider(root, registry.DefaultLimits())
	if err != nil {
		t.Fatalf("NewLocalProvider: %v", err)
	}
	ctxA := tenantCtx(t, "tenant-a")
	ctxB := tenantCtx(t, "tenant-b")
	if err := p.Publish(ctxA, tenantEntry("model-a", "rev-a")); err != nil {
		t.Fatalf("Publish A: %v", err)
	}
	if err := p.Publish(ctxB, tenantEntry("model-b", "rev-b")); err != nil {
		t.Fatalf("Publish B: %v", err)
	}

	if _, err := p.RemoveTenant(ctxB, "tenant-a"); !errors.Is(err, errs.ErrUnauthorized) {
		t.Fatalf("RemoveTenant tenant lain err=%v, ingin ErrUnauthorized", err)
	}
	removed, err := p.RemoveTenant(ctxA, "tenant-a")
	if err != nil || removed != 1 {
		t.Fatalf("RemoveTenant A: removed=%d err=%v", removed, err)
	}
	if _, ok, err := p.Lookup(ctxA, "model-a"); err != nil || ok {
		t.Fatalf("model-a harus hilang sesudah offboarding: ok=%v err=%v", ok, err)
	}
	if _, ok, err := p.Lookup(ctxB, "model-b"); err != nil || !ok {
		t.Fatalf("model-b tidak boleh ikut terhapus: ok=%v err=%v", ok, err)
	}

	p2, err := registry.NewLocalProvider(root, registry.DefaultLimits())
	if err != nil {
		t.Fatalf("reload provider: %v", err)
	}
	if _, ok, err := p2.Lookup(ctxA, "model-a"); err != nil || ok {
		t.Fatalf("penghapusan harus persisten di disk: ok=%v err=%v", ok, err)
	}
}

func TestOwnerSurvivesFileRoundtrip(t *testing.T) {
	root := t.TempDir()
	p, err := registry.NewLocalProvider(root, registry.DefaultLimits())
	if err != nil {
		t.Fatalf("NewLocalProvider: %v", err)
	}
	ctxA := tenantCtx(t, "tenant-a")
	if err := p.Publish(ctxA, tenantEntry("model-a", "rev-a")); err != nil {
		t.Fatalf("Publish: %v", err)
	}
	p2, err := registry.NewLocalProvider(root, registry.DefaultLimits())
	if err != nil {
		t.Fatalf("reload: %v", err)
	}
	got, ok, err := p2.Lookup(ctxA, "model-a")
	if err != nil || !ok {
		t.Fatalf("lookup reload: ok=%v err=%v", ok, err)
	}
	if got.Owner == nil || got.Owner.TenantID != "tenant-a" {
		t.Fatalf("owner harus persisten: %+v", got.Owner)
	}
	if _, _, err := p2.Lookup(tenantCtx(t, "tenant-b"), "model-a"); !errors.Is(err, errs.ErrTenantMismatch) {
		t.Fatalf("isolasi harus tetap berlaku sesudah reload: %v", err)
	}
}
