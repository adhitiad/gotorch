package identity_test

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
	"github.com/adhitiad/gotorch/src/machine"
)

func TestMain(m *testing.M) {
	if err := machine.Check(); err != nil {
		fmt.Fprintln(os.Stderr, "machine check failed:", err)
		os.Exit(1)
	}
	os.Exit(m.Run())
}

func validClient() identity.Principal {
	return identity.Principal{
		Kind:       identity.PrincipalClient,
		ID:         "key-1",
		TenantID:   "tenant-a",
		Roles:      []identity.Role{identity.RoleReader},
		AuthMethod: identity.AuthAPIKey,
	}
}

func TestTenantIDValidate(t *testing.T) {
	for _, bad := range []identity.TenantID{"", " tenant", "tenant ", "ten\x00ant", identity.TenantID(strings.Repeat("a", identity.MaxIDBytes+1))} {
		if err := bad.Validate(); err == nil {
			t.Fatalf("TenantID %q harus ditolak", bad)
		}
	}
	if err := identity.TenantID("tenant-a").Validate(); err != nil {
		t.Fatalf("tenant valid ditolak: %v", err)
	}
}

func TestPrincipalValidateTenantRules(t *testing.T) {
	p := validClient()
	if err := p.Validate(); err != nil {
		t.Fatalf("principal valid ditolak: %v", err)
	}

	p.TenantID = ""
	if err := p.Validate(); err == nil {
		t.Fatal("client tanpa tenant harus ditolak")
	}

	local := identity.Principal{Kind: identity.PrincipalLocal, ID: "embedded-app"}
	if err := local.Validate(); err != nil {
		t.Fatalf("principal lokal tanpa tenant harus valid: %v", err)
	}
	local.AuthMethod = identity.AuthLocal
	if err := local.Validate(); err != nil {
		t.Fatalf("principal lokal valid ditolak: %v", err)
	}
}

func TestPrincipalValidateRejectsBadShapes(t *testing.T) {
	cases := map[string]func(*identity.Principal){
		"kind tidak dikenal": func(p *identity.Principal) { p.Kind = "robot" },
		"id kosong":          func(p *identity.Principal) { p.ID = "" },
		"auth method kosong": func(p *identity.Principal) { p.AuthMethod = "" },
		"role duplikat":      func(p *identity.Principal) { p.Roles = append(p.Roles, identity.RoleReader) },
		"atribut kontrol":    func(p *identity.Principal) { p.Attributes = map[string]string{"x": "a\x00b"} },
		"expiry sebelum auth": func(p *identity.Principal) {
			p.AuthenticatedAt = time.Unix(200, 0)
			p.ExpiresAt = time.Unix(100, 0)
		},
	}
	for name, mutate := range cases {
		t.Run(name, func(t *testing.T) {
			p := validClient()
			mutate(&p)
			if err := p.Validate(); err == nil {
				t.Fatal("principal cacat harus ditolak")
			}
		})
	}
}

func TestPrincipalCloneIsDeep(t *testing.T) {
	p := validClient()
	p.Attributes = map[string]string{"team": "alpha"}
	clone := p.Clone()
	clone.Roles[0] = identity.RoleAdmin
	clone.Attributes["team"] = "beta"
	if p.Roles[0] != identity.RoleReader || p.Attributes["team"] != "alpha" {
		t.Fatal("Clone harus memakai salinan dalam")
	}
}

func TestPrincipalExpiredAndHasRole(t *testing.T) {
	p := validClient()
	p.ExpiresAt = time.Unix(100, 0)
	if !p.Expired(time.Unix(100, 0)) || p.Expired(time.Unix(99, 0)) {
		t.Fatal("batas Expired salah")
	}
	if !p.HasRole(identity.RoleReader) || p.HasRole(identity.RoleAdmin) {
		t.Fatal("HasRole salah")
	}
	if v, ok := p.Attribute("missing"); ok || v != "" {
		t.Fatal("Attribute hilang harus (\"\", false)")
	}
}

func TestResourceOwnerMatchesPrincipal(t *testing.T) {
	p := validClient()
	owner := identity.ResourceOwner{TenantID: "tenant-a", PrincipalID: "key-1"}
	if !owner.MatchesPrincipal(p) {
		t.Fatal("owner yang sama harus cocok")
	}
	owner.PrincipalID = "key-lain"
	if owner.MatchesPrincipal(p) {
		t.Fatal("owner principal lain tidak boleh cocok")
	}
	owner.PrincipalID = ""
	p.TenantID = "tenant-b"
	if owner.MatchesPrincipal(p) {
		t.Fatal("tenant berbeda tidak boleh cocok")
	}
	p.TenantID = "tenant-a"
	owner.ServiceID = "svc-1"
	if owner.MatchesPrincipal(p) {
		t.Fatal("service owner tidak boleh cocok untuk client principal")
	}
	svc := identity.ServiceIdentity{ID: "svc-1", TenantID: "tenant-a", AuthMethod: identity.AuthMTLS}
	if !owner.MatchesPrincipal(svc.Principal()) {
		t.Fatal("service owner harus cocok untuk service principal yang sama")
	}
}

func TestServiceIdentityPrincipal(t *testing.T) {
	svc := identity.ServiceIdentity{
		ID: "worker-1", TenantID: "tenant-a", WorkerID: "w-42",
		Roles: []identity.Role{identity.RoleOperator}, AuthMethod: identity.AuthMTLS,
	}
	if err := svc.Validate(); err != nil {
		t.Fatalf("service identity valid ditolak: %v", err)
	}
	p := svc.Principal()
	if p.Kind != identity.PrincipalService || p.TenantID != "tenant-a" || p.ID != "worker-1" {
		t.Fatalf("konversi salah: %+v", p)
	}
	if err := p.Validate(); err != nil {
		t.Fatalf("principal hasil konversi tidak valid: %v", err)
	}
	svc.WorkerID = strings.Repeat("w", identity.MaxExtendedIDBytes+1)
	if err := svc.Validate(); err == nil {
		t.Fatal("worker ID terlalu panjang harus ditolak")
	}
}

func TestContextPropagation(t *testing.T) {
	ctx := context.Background()
	if _, err := identity.RequirePrincipal(ctx); !errors.Is(err, errs.ErrUnauthenticated) {
		t.Fatalf("RequirePrincipal kosong err=%v, ingin ErrUnauthenticated", err)
	}
	rc := identity.RequestContext{Principal: validClient(), RequestID: "req-1", SessionID: "sess-1"}
	ctx, err := identity.WithRequestContext(ctx, rc)
	if err != nil {
		t.Fatalf("WithRequestContext: %v", err)
	}
	p, err := identity.RequirePrincipal(ctx)
	if err != nil {
		t.Fatalf("RequirePrincipal: %v", err)
	}
	if p.ID != "key-1" || p.TenantID != "tenant-a" {
		t.Fatalf("principal konteks salah: %+v", p)
	}
	tenant, ok := identity.TenantIDFromContext(ctx)
	if !ok || tenant != "tenant-a" {
		t.Fatalf("TenantIDFromContext=%q,%v", tenant, ok)
	}
	got, ok := identity.RequestContextFromContext(ctx)
	if !ok || got.RequestID != "req-1" || got.SessionID != "sess-1" {
		t.Fatalf("RequestContextFromContext salah: %+v,%v", got, ok)
	}
}

func TestWithPrincipalRejectsInvalid(t *testing.T) {
	if _, err := identity.WithPrincipal(context.Background(), identity.Principal{}); err == nil {
		t.Fatal("principal nol harus ditolak WithPrincipal")
	}
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if _, err := identity.WithPrincipal(nil, validClient()); err == nil {
		t.Fatal("ctx nil harus ditolak")
	}
}
