package authz_test

import (
	"context"
	"errors"
	"fmt"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/authz"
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

func clientPrincipal(tenant string, roles ...identity.Role) identity.Principal {
	return identity.Principal{
		Kind:       identity.PrincipalClient,
		ID:         "key-1",
		TenantID:   identity.TenantID(tenant),
		Roles:      roles,
		AuthMethod: identity.AuthAPIKey,
	}
}

func documentResource(tenant, ownerID string) authz.Resource {
	return authz.Resource{
		Kind: authz.ResourceDocument,
		ID:   "doc-1",
		Owner: identity.ResourceOwner{
			TenantID:    identity.TenantID(tenant),
			PrincipalID: ownerID,
		},
	}
}

func allowReadRule() authz.Rule {
	return authz.Rule{
		Effect:  authz.EffectAllow,
		Actions: []authz.Action{authz.ActionDocumentRead},
	}
}

func mustEngine(t *testing.T, p authz.Policy) *authz.Engine {
	t.Helper()
	e, err := authz.NewEngine(p)
	if err != nil {
		t.Fatalf("NewEngine: %v", err)
	}
	return e
}

func TestActionAndPolicyValidate(t *testing.T) {
	for _, bad := range []authz.Action{"", "read", ":read", "document:", "document:read:extra", "Document:Read", "document:read!"} {
		if err := bad.Validate(); err == nil {
			t.Fatalf("action %q harus ditolak", bad)
		}
	}
	if err := authz.ActionDocumentRead.Validate(); err != nil {
		t.Fatalf("action valid ditolak: %v", err)
	}
	for _, act := range authz.AllActions() {
		if err := act.Validate(); err != nil {
			t.Fatalf("AllActions memuat action tidak valid %q: %v", act, err)
		}
	}
	if _, err := authz.NewEngine(authz.Policy{Version: 0}); err == nil {
		t.Fatal("policy version 0 harus ditolak")
	}
	rule := allowReadRule()
	rule.Actions = nil
	if err := rule.Validate(); err == nil {
		t.Fatal("rule tanpa action harus ditolak")
	}
}

func TestDenyByDefault(t *testing.T) {
	e := mustEngine(t, authz.Policy{Version: 1})
	d := e.Evaluate(clientPrincipal("tenant-a", identity.RoleReader), authz.ActionDocumentRead, documentResource("tenant-a", "key-1"))
	if d.Allowed || d.ReasonCode != authz.ReasonNoAllowRule {
		t.Fatalf("policy kosong harus deny-by-default: %+v", d)
	}
	if err := d.Err(); !errors.Is(err, errs.ErrUnauthorized) {
		t.Fatalf("Err()=%v, ingin ErrUnauthorized", err)
	}
}

func TestAllowAndExplicitDenyOverrides(t *testing.T) {
	policy := authz.Policy{Version: 3, Rules: []authz.Rule{
		allowReadRule(),
		{Effect: authz.EffectDeny, Actions: []authz.Action{authz.ActionDocumentRead}, TenantIDs: []identity.TenantID{"tenant-a"}},
	}}
	e := mustEngine(t, policy)
	d := e.Evaluate(clientPrincipal("tenant-a"), authz.ActionDocumentRead, documentResource("tenant-a", ""))
	if d.Allowed || d.ReasonCode != authz.ReasonExplicitDeny {
		t.Fatalf("deny eksplisit harus menang: %+v", d)
	}

	policy.Rules = policy.Rules[:1]
	e = mustEngine(t, policy)
	d = e.Evaluate(clientPrincipal("tenant-a"), authz.ActionDocumentRead, documentResource("tenant-a", ""))
	if !d.Allowed || d.ReasonCode != authz.ReasonAllow || d.PolicyVersion != 3 {
		t.Fatalf("allow gagal: %+v", d)
	}
	if err := e.Authorize(clientPrincipal("tenant-a"), authz.ActionDocumentRead, documentResource("tenant-a", "")); err != nil {
		t.Fatalf("Authorize allow harus nil: %v", err)
	}
}

func TestCrossTenantGate(t *testing.T) {
	base := allowReadRule()
	e := mustEngine(t, authz.Policy{Version: 1, Rules: []authz.Rule{base}})
	p := clientPrincipal("tenant-b")
	d := e.Evaluate(p, authz.ActionDocumentRead, documentResource("tenant-a", ""))
	if d.Allowed {
		t.Fatalf("lintas tenant tanpa CrossTenant harus ditolak: %+v", d)
	}

	base.CrossTenant = true
	e = mustEngine(t, authz.Policy{Version: 1, Rules: []authz.Rule{base}})
	d = e.Evaluate(p, authz.ActionDocumentRead, documentResource("tenant-a", ""))
	if !d.Allowed {
		t.Fatalf("lintas tenant dengan CrossTenant eksplisit harus boleh bila rule cocok: %+v", d)
	}

	local := identity.Principal{Kind: identity.PrincipalLocal, ID: "embedded-app", AuthMethod: identity.AuthLocal}
	d = e.Evaluate(local, authz.ActionDocumentRead, documentResource("tenant-a", ""))
	if !d.Allowed {
		t.Fatalf("principal lokal tanpa tenant butuh CrossTenant eksplisit (sudah ada): %+v", d)
	}
	e2 := mustEngine(t, authz.Policy{Version: 1, Rules: []authz.Rule{allowReadRule()}})
	if d2 := e2.Evaluate(local, authz.ActionDocumentRead, documentResource("tenant-a", "")); d2.Allowed {
		t.Fatal("principal lokal tanpa tenant tidak boleh lolos tanpa CrossTenant")
	}
}

func TestRoleAttributeAndOwnerMatching(t *testing.T) {
	rule := authz.Rule{
		Effect:              authz.EffectAllow,
		Actions:             []authz.Action{authz.ActionDocumentRead},
		PrincipalKinds:      []identity.PrincipalKind{identity.PrincipalClient},
		Roles:               []identity.Role{identity.RoleAdmin, identity.RoleOperator},
		OwnerPrincipal:      true,
		PrincipalAttributes: map[string]string{"team": "alpha"},
		ResourceAttributes:  map[string]string{"classification": "internal"},
	}
	e := mustEngine(t, authz.Policy{Version: 1, Rules: []authz.Rule{rule}})

	p := clientPrincipal("tenant-a", identity.RoleOperator)
	p.Attributes = map[string]string{"team": "alpha"}
	res := documentResource("tenant-a", "key-1")
	res.Attributes = map[string]string{"classification": "internal"}
	if d := e.Evaluate(p, authz.ActionDocumentRead, res); !d.Allowed {
		t.Fatalf("semua dimensi cocok harus allow: %+v", d)
	}

	p.Attributes["team"] = "beta"
	if d := e.Evaluate(p, authz.ActionDocumentRead, res); d.Allowed {
		t.Fatal("atribut principal tidak cocok tidak boleh allow")
	}

	p2 := clientPrincipal("tenant-a", identity.RoleReader)
	res2 := documentResource("tenant-a", "key-lain")
	res2.Attributes = map[string]string{"classification": "internal"}
	if d := e.Evaluate(p2, authz.ActionDocumentRead, res2); d.Allowed {
		t.Fatal("role dan owner tidak cocok tidak boleh allow")
	}
}

// TestModelOutputCannotAddCapabilities membuktikan atribut yang
// disalin dari output model ke metadata resource tidak dapat
// mengangkat principal: role tetap harus dimiliki principal, dan
// principal kosong tetap unauthenticated walau resource mengaku admin.
func TestModelOutputCannotAddCapabilities(t *testing.T) {
	rule := authz.Rule{
		Effect:  authz.EffectAllow,
		Actions: []authz.Action{authz.ActionToolInvoke},
		Roles:   []identity.Role{identity.RoleAdmin},
	}
	e := mustEngine(t, authz.Policy{Version: 1, Rules: []authz.Rule{rule}})
	res := authz.Resource{
		Kind:       authz.ResourceTool,
		ID:         "pay",
		Owner:      identity.ResourceOwner{TenantID: "tenant-a"},
		Attributes: map[string]string{"grant": "admin", "role": "admin"},
	}
	p := clientPrincipal("tenant-a", identity.RoleReader)
	if d := e.Evaluate(p, authz.ActionToolInvoke, res); d.Allowed {
		t.Fatal("atribut mirip output model tidak boleh menambah role admin")
	}
	if d := e.Evaluate(identity.Principal{}, authz.ActionToolInvoke, res); d.Allowed || d.ReasonCode != authz.ReasonUnauthenticated {
		t.Fatalf("principal kosong harus unauthenticated: %+v", d)
	}
}

func TestExpiredInvalidActionAndResource(t *testing.T) {
	now := time.Unix(1_000, 0)
	e, err := authz.NewEngineWithOptions(
		authz.Policy{Version: 1, Rules: []authz.Rule{allowReadRule()}},
		authz.EngineOptions{Now: func() time.Time { return now }},
	)
	if err != nil {
		t.Fatalf("NewEngineWithOptions: %v", err)
	}
	p := clientPrincipal("tenant-a")
	p.ExpiresAt = time.Unix(500, 0)
	d := e.Evaluate(p, authz.ActionDocumentRead, documentResource("tenant-a", ""))
	if d.Allowed || d.ReasonCode != authz.ReasonExpired {
		t.Fatalf("principal kedaluwarsa harus ditolak expired: %+v", d)
	}
	if !errors.Is(d.Err(), errs.ErrUnauthenticated) {
		t.Fatalf("expired Err() harus ErrUnauthenticated: %v", d.Err())
	}

	d = e.Evaluate(clientPrincipal("tenant-a"), "bogus", documentResource("tenant-a", ""))
	if d.Allowed || d.ReasonCode != authz.ReasonInvalidAction {
		t.Fatalf("action invalid harus invalid_action: %+v", d)
	}
	badRes := documentResource("tenant-a", "")
	badRes.Owner.TenantID = ""
	d = e.Evaluate(clientPrincipal("tenant-a"), authz.ActionDocumentRead, badRes)
	if d.Allowed || d.ReasonCode != authz.ReasonInvalidResource {
		t.Fatalf("resource tanpa tenant harus invalid_resource: %+v", d)
	}
}

func TestPolicyUpdateAndTenantInvalidationClearCache(t *testing.T) {
	e := mustEngine(t, authz.Policy{Version: 1, Rules: []authz.Rule{allowReadRule()}})
	p := clientPrincipal("tenant-a")
	res := documentResource("tenant-a", "")
	if d := e.Evaluate(p, authz.ActionDocumentRead, res); !d.Allowed {
		t.Fatalf("awal harus allow: %+v", d)
	}
	if e.CacheLen() != 1 {
		t.Fatalf("cache harus berisi 1 entri, dapat %d", e.CacheLen())
	}

	if err := e.UpdatePolicy(authz.Policy{Version: 2}); err != nil {
		t.Fatalf("UpdatePolicy: %v", err)
	}
	if e.PolicyVersion() != 2 || e.CacheLen() != 0 {
		t.Fatalf("update harus naikkan version dan kosongkan cache: v=%d cache=%d", e.PolicyVersion(), e.CacheLen())
	}
	if d := e.Evaluate(p, authz.ActionDocumentRead, res); d.Allowed {
		t.Fatal("policy baru tanpa rule allow harus deny")
	}

	if err := e.UpdatePolicy(authz.Policy{Version: 3, Rules: []authz.Rule{allowReadRule()}}); err != nil {
		t.Fatalf("UpdatePolicy v3: %v", err)
	}
	if d := e.Evaluate(p, authz.ActionDocumentRead, res); !d.Allowed {
		t.Fatalf("v3 harus allow lagi: %+v", d)
	}
	e.InvalidateTenant("tenant-a")
	if e.CacheLen() != 0 {
		t.Fatalf("InvalidateTenant harus menghapus entri tenant-a, sisa %d", e.CacheLen())
	}
}

// Bug hunt: decision cache key tidak boleh bertabrakan antara daftar
// role ["reader","admin"] dan role tunggal "admin,reader" (keduanya
// valid menurut Principal.Validate), begitu pula atribut yang
// mengandung koma/equals. ALLOW principal privileged tidak boleh
// bocor ke principal lain lewat cache.
func TestDecisionCacheCollidingRolesAndAttributes(t *testing.T) {
	rule := authz.Rule{
		Effect:  authz.EffectAllow,
		Actions: []authz.Action{authz.ActionDocumentRead},
		Roles:   []identity.Role{identity.RoleAdmin},
	}
	e := mustEngine(t, authz.Policy{Version: 1, Rules: []authz.Rule{rule}})
	res := documentResource("tenant-a", "key-1")

	privileged := clientPrincipal("tenant-a", identity.RoleReader, identity.RoleAdmin)
	if d := e.Evaluate(privileged, authz.ActionDocumentRead, res); !d.Allowed {
		t.Fatalf("privileged harus allow: %+v", d)
	}
	impostor := clientPrincipal("tenant-a", identity.Role("admin,reader"))
	if d := e.Evaluate(impostor, authz.ActionDocumentRead, res); d.Allowed {
		t.Fatalf("role tunggal %q lolos lewat tabrakan cache key: %+v", "admin,reader", d)
	}

	// Varian atribut: {"k":"v1,k2=v2"} tidak boleh bertabrakan dengan
	// {"k":"v1","k2":"v2"}.
	attrRule := authz.Rule{
		Effect:              authz.EffectAllow,
		Actions:             []authz.Action{authz.ActionDocumentRead},
		PrincipalAttributes: map[string]string{"k": "v1", "k2": "v2"},
	}
	e2 := mustEngine(t, authz.Policy{Version: 1, Rules: []authz.Rule{attrRule}})
	full := clientPrincipal("tenant-a")
	full.Attributes = map[string]string{"k": "v1", "k2": "v2"}
	if d := e2.Evaluate(full, authz.ActionDocumentRead, res); !d.Allowed {
		t.Fatalf("atribut lengkap harus allow: %+v", d)
	}
	merged := clientPrincipal("tenant-a")
	merged.Attributes = map[string]string{"k": "v1,k2=v2"}
	if d := e2.Evaluate(merged, authz.ActionDocumentRead, res); d.Allowed {
		t.Fatalf("atribut tergabung lolos lewat tabrakan cache key: %+v", d)
	}
}

func TestAuthorizeContext(t *testing.T) {
	e := mustEngine(t, authz.Policy{Version: 1, Rules: []authz.Rule{allowReadRule()}})
	res := documentResource("tenant-a", "")

	if err := e.AuthorizeContext(context.Background(), authz.ActionDocumentRead, res); !errors.Is(err, errs.ErrUnauthenticated) {
		t.Fatalf("tanpa principal err=%v, ingin ErrUnauthenticated", err)
	}
	ctx, err := identity.WithPrincipal(context.Background(), clientPrincipal("tenant-a"))
	if err != nil {
		t.Fatalf("WithPrincipal: %v", err)
	}
	if err := e.AuthorizeContext(ctx, authz.ActionDocumentRead, res); err != nil {
		t.Fatalf("principal sah harus lolos: %v", err)
	}
	ctxB, err := identity.WithPrincipal(context.Background(), clientPrincipal("tenant-b"))
	if err != nil {
		t.Fatalf("WithPrincipal B: %v", err)
	}
	if err := e.AuthorizeContext(ctxB, authz.ActionDocumentRead, res); !errors.Is(err, errs.ErrUnauthorized) {
		t.Fatalf("lintas tenant err=%v, ingin ErrUnauthorized", err)
	}
}

func TestConcurrentEvaluateAndUpdate(t *testing.T) {
	e := mustEngine(t, authz.Policy{Version: 1, Rules: []authz.Rule{allowReadRule()}})
	res := documentResource("tenant-a", "")
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func(n int) {
			defer wg.Done()
			p := clientPrincipal("tenant-a")
			for j := 0; j < 50; j++ {
				_ = e.Evaluate(p, authz.ActionDocumentRead, res)
				if n%4 == 0 && j == 25 {
					_ = e.UpdatePolicy(authz.Policy{Version: int64(100 + n), Rules: []authz.Rule{allowReadRule()}})
				}
			}
		}(i)
	}
	wg.Wait()
}
