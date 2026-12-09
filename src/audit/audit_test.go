package audit_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/audit"
	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/credential"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
	"github.com/adhitiad/gotorch/src/quota"
)

func mustStore(t *testing.T, cfg audit.Config) *audit.Store {
	t.Helper()
	s, err := audit.NewStore(cfg)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	return s
}

func sampleRecord(id string) audit.Record {
	return audit.Record{
		EventID:   id,
		TenantID:  "tenant-a",
		ActorKind: identity.PrincipalClient,
		ActorID:   "key-1",
		Category:  audit.CategoryAuthorization,
		Action:    authz.ActionDocumentRead,
		Outcome:   audit.OutcomeAllowed,
		Decision:  &audit.DecisionRef{PolicyVersion: 3, ReasonCode: authz.ReasonAllow, RuleIndex: 0},
	}
}

func TestAppendChainAndVerify(t *testing.T) {
	s := mustStore(t, audit.Config{})
	ctx := context.Background()
	ev1, _, err := s.Append(ctx, sampleRecord("e1"))
	if err != nil {
		t.Fatalf("Append 1: %v", err)
	}
	ev2, _, err := s.Append(ctx, sampleRecord("e2"))
	if err != nil {
		t.Fatalf("Append 2: %v", err)
	}
	if ev1.Sequence != 1 || ev2.Sequence != 2 || ev2.PrevHash != ev1.Hash || ev1.Hash == "" {
		t.Fatalf("chain salah: %+v -> %+v", ev1, ev2)
	}
	if err := s.Verify(ctx); err != nil {
		t.Fatalf("Verify: %v", err)
	}
	head := s.Head()
	if head.Sequence != 2 || head.Hash != ev2.Hash || head.Retained != 2 {
		t.Fatalf("Head salah: %+v", head)
	}
	events := s.Events(audit.Filter{TenantID: "tenant-a"})
	if len(events) != 2 || events[0].Sequence != 1 {
		t.Fatalf("Events filter salah: %+v", events)
	}
	if got := s.Events(audit.Filter{TenantID: "tenant-b"}); len(got) != 0 {
		t.Fatalf("filter tenant lain harus kosong: %+v", got)
	}
}

func TestDuplicateEventIDReturnsExisting(t *testing.T) {
	s := mustStore(t, audit.Config{})
	ctx := context.Background()
	first, res1, err := s.Append(ctx, sampleRecord("dup-1"))
	if err != nil || res1.Duplicate {
		t.Fatalf("Append pertama: res=%+v err=%v", res1, err)
	}
	again, res2, err := s.Append(ctx, sampleRecord("dup-1"))
	if err != nil || !res2.Duplicate {
		t.Fatalf("Append duplikat: res=%+v err=%v", res2, err)
	}
	if again.Sequence != first.Sequence || again.Hash != first.Hash {
		t.Fatal("duplikat harus mengembalikan event tersimpan yang sama")
	}
	if s.Stats().Recorded != 1 || s.Stats().Duplicates != 1 {
		t.Fatalf("stats salah: %+v", s.Stats())
	}
}

func TestDuplicateEventIDRejectsDifferentContent(t *testing.T) {
	s := mustStore(t, audit.Config{})
	ctx := context.Background()
	if _, _, err := s.Append(ctx, sampleRecord("dup-conflict")); err != nil {
		t.Fatalf("Append pertama: %v", err)
	}
	conflict := sampleRecord("dup-conflict")
	conflict.Outcome = audit.OutcomeDenied
	if _, _, err := s.Append(ctx, conflict); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("konflik EventID err=%v, ingin ErrInvalidArgument", err)
	}
	if s.Stats().Recorded != 1 || s.Stats().Duplicates != 0 {
		t.Fatalf("konflik tidak boleh tercatat sebagai duplikat: %+v", s.Stats())
	}
	if err := s.Verify(ctx); err != nil {
		t.Fatalf("Verify: %v", err)
	}
}

func TestRecordDecisionSanitizesInvalidInput(t *testing.T) {
	s := mustStore(t, audit.Config{})
	p := identity.Principal{
		Kind: identity.PrincipalClient, ID: "key-1",
		TenantID: "tenant-a", AuthMethod: identity.AuthAPIKey,
	}
	res := authz.Resource{
		Kind:  "Bukan Kind Valid",
		ID:    " id-dengan-spasi-di-awal",
		Owner: identity.ResourceOwner{TenantID: "tenant-b"},
	}
	d := authz.Decision{ReasonCode: authz.ReasonInvalidAction, PolicyVersion: 1, RuleIndex: -1}
	s.RecordDecision(p, "BUKAN ACTION", res, d)

	events := s.Events(audit.Filter{Category: audit.CategoryAuthorization})
	if len(events) != 1 {
		t.Fatalf("keputusan input tidak valid harus tetap tercatat: %+v", events)
	}
	ev := events[0]
	if ev.Action != "policy:invalid_action" {
		t.Fatalf("action tidak disanitasi: %q", ev.Action)
	}
	if ev.ResourceKind != "" || ev.ResourceID != "" {
		t.Fatalf("resource tidak valid tidak boleh disimpan: %+v", ev)
	}
	if ev.TenantID != "tenant-b" || ev.Details["actor_tenant"] != "tenant-a" {
		t.Fatalf("atribusi lintas tenant salah: tenant=%q details=%+v", ev.TenantID, ev.Details)
	}
	if ev.ActorID != "key-1" || ev.Decision == nil || ev.Decision.ReasonCode != authz.ReasonInvalidAction {
		t.Fatalf("aktor/decision salah: %+v", ev)
	}
	if err := s.Verify(context.Background()); err != nil {
		t.Fatalf("Verify: %v", err)
	}
}

func TestRetentionEvictionKeepsVerifiableChain(t *testing.T) {
	s := mustStore(t, audit.Config{MaxEvents: 2})
	ctx := context.Background()
	for _, id := range []string{"e1", "e2", "e3"} {
		if _, _, err := s.Append(ctx, sampleRecord(id)); err != nil {
			t.Fatalf("Append %s: %v", id, err)
		}
	}
	head := s.Head()
	if head.Retained != 2 || head.Evicted != 1 || head.AnchorHash == "" {
		t.Fatalf("head retensi salah: %+v", head)
	}
	if err := s.Verify(ctx); err != nil {
		t.Fatalf("rantai tersisa harus tetap terverifikasi dari anchor: %v", err)
	}
	events := s.Events(audit.Filter{})
	if len(events) != 2 || events[0].EventID != "e2" || events[1].EventID != "e3" {
		t.Fatalf("event tersisa salah: %+v", events)
	}
	if events[0].PrevHash != head.AnchorHash {
		t.Fatal("event pertama yang dipertahankan harus menaut ke anchor")
	}
}

func TestExportJSONLines(t *testing.T) {
	s := mustStore(t, audit.Config{})
	ctx := context.Background()
	if _, _, err := s.Append(ctx, sampleRecord("e1")); err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := s.Export(ctx, &buf); err != nil {
		t.Fatalf("Export: %v", err)
	}
	var ev audit.Event
	if err := json.Unmarshal(bytes.TrimSpace(buf.Bytes()), &ev); err != nil {
		t.Fatalf("output ekspor bukan JSON event: %v", err)
	}
	if ev.EventID != "e1" || ev.Hash == "" || ev.Sequence != 1 {
		t.Fatalf("event ekspor salah: %+v", ev)
	}
}

func TestExplainDecisionOmitsProtectedValues(t *testing.T) {
	text := audit.ExplainDecision(audit.DecisionRef{PolicyVersion: 7, ReasonCode: authz.ReasonExplicitDeny, RuleIndex: 2})
	if !strings.Contains(text, "policy version 7") || !strings.Contains(text, "rule 2") {
		t.Fatalf("penjelasan salah: %s", text)
	}
	if strings.Contains(text, "tenant") || strings.Contains(text, "doc") {
		t.Fatalf("penjelasan tidak boleh memuat nilai terproteksi: %s", text)
	}
	unknown := audit.ExplainDecision(audit.DecisionRef{ReasonCode: "bogus"})
	if !strings.Contains(unknown, "unknown") {
		t.Fatalf("reason tak dikenal harus dijelaskan generik: %s", unknown)
	}
}

func TestRecordValidationRejectsBadShapes(t *testing.T) {
	s := mustStore(t, audit.Config{})
	ctx := context.Background()
	bad := sampleRecord("bad-1")
	bad.Action = "READ"
	if _, _, err := s.Append(ctx, bad); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("action tak valid err=%v", err)
	}
	bad = sampleRecord("bad-2")
	bad.Details = map[string]string{"prompt": strings.Repeat("x", 300)}
	if _, _, err := s.Append(ctx, bad); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("detail terlalu panjang err=%v", err)
	}
}

func TestAuthzEngineRecorderWiring(t *testing.T) {
	store := mustStore(t, audit.Config{})
	engine, err := authz.NewEngineWithOptions(authz.Policy{Version: 5, Rules: []authz.Rule{{
		Effect:  authz.EffectAllow,
		Actions: []authz.Action{authz.ActionDocumentRead},
	}}}, authz.EngineOptions{Recorder: store})
	if err != nil {
		t.Fatalf("NewEngine: %v", err)
	}
	p := identity.Principal{Kind: identity.PrincipalClient, ID: "key-1", TenantID: "tenant-a", AuthMethod: identity.AuthAPIKey}
	res := authz.Resource{Kind: authz.ResourceDocument, ID: "doc-1", Owner: identity.ResourceOwner{TenantID: "tenant-a"}}
	decision := engine.Evaluate(p, authz.ActionDocumentRead, res)
	if !decision.Allowed {
		t.Fatalf("decision=%+v", decision)
	}
	events := store.Events(audit.Filter{Category: audit.CategoryAuthorization})
	if len(events) != 1 {
		t.Fatalf("events=%+v, ingin 1 dari recorder engine", events)
	}
	ev := events[0]
	if ev.Decision == nil || ev.Decision.PolicyVersion != 5 || ev.Decision.ReasonCode != authz.ReasonAllow {
		t.Fatalf("decision ref salah: %+v", ev.Decision)
	}
	if ev.Outcome != audit.OutcomeAllowed || ev.ActorID != "key-1" {
		t.Fatalf("event salah: %+v", ev)
	}
	if err := store.Verify(context.Background()); err != nil {
		t.Fatalf("Verify: %v", err)
	}
}

func TestQuotaExceededRecorderWiring(t *testing.T) {
	store := mustStore(t, audit.Config{})
	manager, err := quota.NewManager(quota.Config{
		Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
			quota.DimensionConcurrency: {MaxInFlight: 1},
		}},
		Recorder: store,
	})
	if err != nil {
		t.Fatalf("NewManager: %v", err)
	}
	p := identity.Principal{Kind: identity.PrincipalClient, ID: "key-1", TenantID: "tenant-a", AuthMethod: identity.AuthAPIKey}
	ctx, err := identity.WithPrincipal(context.Background(), p)
	if err != nil {
		t.Fatalf("WithPrincipal: %v", err)
	}
	costs := map[quota.Dimension]int64{quota.DimensionConcurrency: 1}
	r, err := manager.Reserve(ctx, costs, quota.ReserveOptions{})
	if err != nil {
		t.Fatalf("Reserve 1: %v", err)
	}
	defer r.Release()
	if _, err := manager.Reserve(ctx, costs, quota.ReserveOptions{}); err == nil {
		t.Fatal("Reserve kedua harus ditolak kuota")
	}
	events := store.Events(audit.Filter{Category: audit.CategoryQuota})
	if len(events) != 1 {
		t.Fatalf("quota events=%+v, ingin 1", events)
	}
	if events[0].Details["dimension"] != "concurrency" || events[0].Outcome != audit.OutcomeDenied {
		t.Fatalf("event kuota salah: %+v", events[0])
	}
}

func TestCredentialRecorderWiringAndRevokeTenant(t *testing.T) {
	store := mustStore(t, audit.Config{})
	provider, err := credential.NewStaticProvider(credential.Config{Recorder: store})
	if err != nil {
		t.Fatalf("NewStaticProvider: %v", err)
	}
	ctx := context.Background()
	issued, err := provider.Issue(ctx, credential.IssueRequest{
		TenantID: "tenant-a", SubjectID: "svc", Kind: credential.KindService, WorkerID: "w-1",
		Actions: []authz.Action{authz.ActionToolInvoke}, TTL: time.Hour,
	})
	if err != nil {
		t.Fatalf("Issue: %v", err)
	}
	events := store.Events(audit.Filter{Category: audit.CategoryAdministrative})
	if len(events) != 1 || events[0].Action != credential.ActionCredentialIssue {
		t.Fatalf("events issue=%+v", events)
	}
	removed, err := provider.RevokeTenant(ctx, "tenant-a")
	if err != nil || removed != 1 {
		t.Fatalf("RevokeTenant: removed=%d err=%v", removed, err)
	}
	if _, err := provider.Authenticate(ctx, issued.Secret()); !errors.Is(err, credential.ErrCredentialRevoked) {
		t.Fatalf("secret tenant yang dioffboard err=%v, ingin revoked", err)
	}
	revokes := store.Events(audit.Filter{Action: string(credential.ActionCredentialRevoke)})
	if len(revokes) != 1 {
		t.Fatalf("revoke events=%+v, ingin 1", revokes)
	}
	if err := store.Verify(ctx); err != nil {
		t.Fatalf("Verify: %v", err)
	}
}
