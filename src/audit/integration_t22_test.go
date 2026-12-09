package audit_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/audit"
	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/credential"
	"github.com/adhitiad/gotorch/src/identity"
	"github.com/adhitiad/gotorch/src/metering"
	"github.com/adhitiad/gotorch/src/quota"
)

// TestT22EndToEndTenantGovernance adalah integration test
// multi-tenant T22.7: credential scoped, keputusan authz, kuota
// derivatif tetangga berisik, metering idempoten, pencabutan, dan
// rantai audit yang terverifikasi dalam satu skenario.
func TestT22EndToEndTenantGovernanceScenario(t *testing.T) {
	ctx := context.Background()
	store := mustStore(t, audit.Config{})
	provider, err := credential.NewStaticProvider(credential.Config{Recorder: store})
	if err != nil {
		t.Fatalf("NewStaticProvider: %v", err)
	}
	issuedA, err := provider.Issue(ctx, credential.IssueRequest{
		TenantID: "tenant-a", SubjectID: "echo-op", Kind: credential.KindTool,
		ToolName: "echo", SecretScopes: []string{"echo:run"}, TTL: time.Hour,
	})
	if err != nil {
		t.Fatalf("Issue A: %v", err)
	}
	issuedB, err := provider.Issue(ctx, credential.IssueRequest{
		TenantID: "tenant-b", SubjectID: "worker-svc", Kind: credential.KindService,
		WorkerID: "w-1", TTL: time.Hour,
	})
	if err != nil {
		t.Fatalf("Issue B: %v", err)
	}
	authA, err := provider.Authenticate(ctx, issuedA.Secret())
	if err != nil {
		t.Fatalf("Authenticate A: %v", err)
	}
	authB, err := provider.Authenticate(ctx, issuedB.Secret())
	if err != nil {
		t.Fatalf("Authenticate B: %v", err)
	}
	ctxA, err := credential.WithPrincipalContext(ctx, authA)
	if err != nil {
		t.Fatalf("ctx A: %v", err)
	}
	ctxB, err := credential.WithPrincipalContext(ctx, authB)
	if err != nil {
		t.Fatalf("ctx B: %v", err)
	}

	engine, err := authz.NewEngineWithOptions(authz.Policy{Version: 1, Rules: []authz.Rule{{
		Effect:  authz.EffectAllow,
		Actions: []authz.Action{authz.ActionDocumentRead},
	}}}, authz.EngineOptions{Recorder: store})
	if err != nil {
		t.Fatalf("NewEngine: %v", err)
	}
	ownRes := authz.Resource{Kind: authz.ResourceDocument, ID: "doc-a", Owner: identity.ResourceOwner{TenantID: "tenant-a"}}
	foreignRes := authz.Resource{Kind: authz.ResourceDocument, ID: "doc-b", Owner: identity.ResourceOwner{TenantID: "tenant-b"}}
	if d := engine.Evaluate(authA.Principal, authz.ActionDocumentRead, ownRes); !d.Allowed {
		t.Fatalf("akses dokumen sendiri harus allow: %+v", d)
	}
	if d := engine.Evaluate(authA.Principal, authz.ActionDocumentRead, foreignRes); d.Allowed {
		t.Fatal("akses dokumen tenant lain harus deny")
	}

	manager, err := quota.NewManager(quota.Config{
		Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
			quota.DimensionConcurrency: {MaxInFlight: 1},
		}},
		Recorder: store,
	})
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	costs := map[quota.Dimension]int64{quota.DimensionConcurrency: 1}
	heldA, err := manager.Reserve(ctxA, costs, quota.ReserveOptions{})
	if err != nil {
		t.Fatalf("Reserve A: %v", err)
	}
	if _, err := manager.Reserve(ctxA, costs, quota.ReserveOptions{}); err == nil {
		t.Fatal("tenant-a yang berisik harus ditolak limitnya sendiri")
	}
	heldB, err := manager.Reserve(ctxB, costs, quota.ReserveOptions{})
	if err != nil {
		t.Fatalf("tenant-b tidak boleh terpengaruh kebisingan tenant-a: %v", err)
	}
	heldB.Release()
	heldA.Release()

	collector, err := metering.NewCollector(metering.Config{})
	if err != nil {
		t.Fatalf("NewCollector: %v", err)
	}
	start := time.Unix(3600, 0).UTC()
	usageEvent := metering.Event{
		SchemaVersion: metering.CurrentSchemaVersion,
		EventID:       "usage-1",
		TenantID:      "tenant-a",
		Kind:          metering.KindInputTokens,
		Value:         100,
		Unit:          metering.UnitTokens,
		Provenance:    metering.ProvenanceMeasured,
		Source:        "gateway.router",
		IntervalStart: start,
		IntervalEnd:   start.Add(time.Second),
		OccurredAt:    start.Add(time.Second),
	}
	if _, err := collector.Record(ctx, usageEvent); err != nil {
		t.Fatalf("Record usage: %v", err)
	}
	dup, err := collector.Record(ctx, usageEvent)
	if err != nil || !dup.Duplicate {
		t.Fatalf("replay usage harus dedup: dup=%+v err=%v", dup, err)
	}

	revoked, err := provider.RevokeTenant(ctx, "tenant-a")
	if err != nil || revoked != 1 {
		t.Fatalf("RevokeTenant: revoked=%d err=%v", revoked, err)
	}
	if _, err := provider.Authenticate(ctx, issuedA.Secret()); !errors.Is(err, credential.ErrCredentialRevoked) {
		t.Fatalf("credential tenant yang dioffboard err=%v, ingin revoked", err)
	}

	if err := store.Verify(ctx); err != nil {
		t.Fatalf("rantai audit harus terverifikasi: %v", err)
	}
	authzEvents := store.Events(audit.Filter{Category: audit.CategoryAuthorization})
	var allowed, denied int
	for _, ev := range authzEvents {
		switch ev.Outcome {
		case audit.OutcomeAllowed:
			allowed++
		case audit.OutcomeDenied:
			denied++
		}
	}
	if allowed != 1 || denied != 1 {
		t.Fatalf("keputusan tercatat allowed=%d denied=%d, ingin 1/1: %+v", allowed, denied, authzEvents)
	}
	if got := store.Events(audit.Filter{Category: audit.CategoryQuota}); len(got) != 1 {
		t.Fatalf("quota events=%+v, ingin 1", got)
	}
	admin := store.Events(audit.Filter{Category: audit.CategoryAdministrative})
	if len(admin) < 3 {
		t.Fatalf("administrative events=%+v, ingin minimal issue A, issue B, revoke A", admin)
	}

	// Kepatuhan: tidak ada secret atau konten pada ekspor accounting/audit.
	var auditBuf bytes.Buffer
	if err := store.Export(ctx, &auditBuf); err != nil {
		t.Fatalf("Export audit: %v", err)
	}
	aggData, err := json.Marshal(collector.Aggregates())
	if err != nil {
		t.Fatalf("Marshal agregat: %v", err)
	}
	for name, data := range map[string]string{
		"audit":    auditBuf.String(),
		"metering": string(aggData),
	} {
		for _, secret := range []string{issuedA.Secret(), issuedB.Secret(), "PROMPT-SENTINEL-XYZ"} {
			if strings.Contains(data, secret) {
				t.Fatalf("ekspor %s membocorkan nilai terlarang", name)
			}
		}
	}
	assertNoContentFields(t, metering.Event{}, audit.Event{}, quota.Usage{}, credential.Credential{})
}

func assertNoContentFields(t *testing.T, values ...any) {
	t.Helper()
	// Nama persis yang dilarang membawa nilai konten/secret itu
	// sendiri. Field seperti SecretScopes lolos dengan sengaja:
	// field itu menyimpan nama scope, bukan nilai secret.
	deniedExact := map[string]bool{
		"prompt": true, "secret": true, "password": true, "content": true, "text": true,
	}
	deniedSubstring := []string{"documentcontent", "tooloutput", "completiontext"}
	for _, value := range values {
		for _, name := range fieldNamesOf(reflect.TypeOf(value)) {
			lower := strings.ToLower(name)
			if deniedExact[lower] {
				t.Fatalf("tipe %T memiliki field %q yang dapat membawa konten/secret", value, name)
			}
			for _, bad := range deniedSubstring {
				if strings.Contains(lower, bad) {
					t.Fatalf("tipe %T memiliki field %q yang dapat membawa konten/secret", value, name)
				}
			}
		}
	}
}

func fieldNamesOf(typ reflect.Type) []string {
	var out []string
	for typ.Kind() == reflect.Pointer {
		typ = typ.Elem()
	}
	if typ.Kind() != reflect.Struct {
		return out
	}
	for i := 0; i < typ.NumField(); i++ {
		field := typ.Field(i)
		out = append(out, field.Name)
		fieldType := field.Type
		for fieldType.Kind() == reflect.Pointer {
			fieldType = fieldType.Elem()
		}
		if fieldType.Kind() == reflect.Struct && field.Anonymous {
			out = append(out, fieldNamesOf(fieldType)...)
		}
	}
	return out
}
