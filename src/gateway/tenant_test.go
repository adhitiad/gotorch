package gateway

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/audit"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

func TestRouterIdempotencyPartitionedByTenant(t *testing.T) {
	worker := newFakeWorkerExec()
	fx := newRouterFixture(t, RouterConfig{
		Policy:    PolicyWorkersOnly,
		Executors: map[string]WorkerExecutor{"worker-1": worker},
	})
	fx.registerWorker(t, "worker-1", nil)

	reqA := chatReq("hello")
	reqA.TenantID = "tenant-a"
	reqA.IdempotencyKey = "key-1"
	if _, err := fx.router.Execute(context.Background(), reqA); err != nil {
		t.Fatalf("Execute A: %v", err)
	}
	if chat, _, _ := worker.counts(); chat != 1 {
		t.Fatalf("chat calls=%d want 1", chat)
	}

	reqB := reqA
	reqB.TenantID = "tenant-b"
	if _, err := fx.router.Execute(context.Background(), reqB); err != nil {
		t.Fatalf("Execute B: %v", err)
	}
	if chat, _, _ := worker.counts(); chat != 2 {
		t.Fatalf("tenant-b tidak boleh menerima hasil cache tenant-a: chat=%d", chat)
	}

	if _, err := fx.router.Execute(context.Background(), reqA); err != nil {
		t.Fatalf("Execute A ulang: %v", err)
	}
	if chat, _, _ := worker.counts(); chat != 2 {
		t.Fatalf("replay tenant sama harus dedup: chat=%d", chat)
	}
}

func TestAffinityAndQueueKeysIncludeTenant(t *testing.T) {
	if affinityKey("tenant-a", "sess", "model") == affinityKey("tenant-b", "sess", "model") {
		t.Fatal("kunci afinita harus berbeda per tenant")
	}
	if got := (RouteRequest{TenantID: "tenant-a"}).queueKey(); got != "tenant:tenant-a" {
		t.Fatalf("queueKey tenant=%q", got)
	}
	if got := (RouteRequest{}).queueKey(); got != "default" {
		t.Fatalf("queueKey lokal=%q", got)
	}
	if got := (RouteRequest{TenantID: "tenant-a", QueueKey: "explicit"}).queueKey(); got != "explicit" {
		t.Fatalf("QueueKey eksplisit harus menang: %q", got)
	}
}

func TestBatcherPartitionedByTenant(t *testing.T) {
	worker := newFakeWorkerExec()
	fx := newRouterFixture(t, RouterConfig{
		Policy:        PolicyWorkersOnly,
		Executors:     map[string]WorkerExecutor{"worker-1": worker},
		EmbedBatching: &BatcherConfig{},
	})
	cand := &candidate{workerID: "worker-1", executor: worker}
	bA, err := fx.router.batcherFor(cand, "tenant-a")
	if err != nil {
		t.Fatalf("batcherFor A: %v", err)
	}
	bB, err := fx.router.batcherFor(cand, "tenant-b")
	if err != nil {
		t.Fatalf("batcherFor B: %v", err)
	}
	if bA == bB {
		t.Fatal("batcher embed harus terpisah per tenant")
	}
	bA2, err := fx.router.batcherFor(cand, "tenant-a")
	if err != nil || bA2 != bA {
		t.Fatal("batcher tenant sama harus dipakai ulang")
	}
}

func TestClientIdentityPrincipalBridge(t *testing.T) {
	ctx := withClientIdentity(context.Background(), ClientIdentity{
		TenantID: "tenant-a", KeyID: "key-1", Scopes: []Scope{ScopeChatCreate},
	})
	p, err := identity.RequirePrincipal(ctx)
	if err != nil {
		t.Fatalf("RequirePrincipal: %v", err)
	}
	if p.Kind != identity.PrincipalClient || p.TenantID != "tenant-a" || p.ID != "key-1" {
		t.Fatalf("principal jembatan salah: %+v", p)
	}
	id, ok := ctx.Value(identityKey{}).(ClientIdentity)
	if !ok || id.TenantID != "tenant-a" {
		t.Fatal("ClientIdentity lama harus tetap tersedia di konteks")
	}

	legacyCtx := withClientIdentity(context.Background(), ClientIdentity{KeyID: "legacy-token", Scopes: AllScopes()})
	if _, err := identity.RequirePrincipal(legacyCtx); !errors.Is(err, errs.ErrUnauthenticated) {
		t.Fatalf("err=%v, ingin ErrUnauthenticated (legacy tanpa tenant bukan principal)", err)
	}
}

func TestGatewayAuditSinkBridgesToStore(t *testing.T) {
	store, err := audit.NewStore(audit.Config{})
	if err != nil {
		t.Fatal(err)
	}
	sink := GatewayAuditSink(store)
	sink(AuditEvent{
		RequestID: "req-1", TenantID: "tenant-a", KeyID: "key-1",
		Action: "auth.failed", Outcome: "denied",
	})
	sink(AuditEvent{
		RequestID: "req-2", TenantID: "tenant-a", KeyID: "key-1", WorkerID: "worker-1",
		Action: "chat.create", ModelID: "demo-model", Outcome: "ok",
	})
	if err := store.Verify(context.Background()); err != nil {
		t.Fatalf("Verify: %v", err)
	}
	events := store.Events(audit.Filter{TenantID: "tenant-a"})
	if len(events) != 2 {
		t.Fatalf("events=%+v, ingin 2", events)
	}
	if events[0].Category != audit.CategoryAuthentication || events[0].Outcome != audit.OutcomeDenied || events[0].Action != "auth:failed" {
		t.Fatalf("event auth salah: %+v", events[0])
	}
	if events[1].Outcome != audit.OutcomeSuccess || events[1].ResourceID != "demo-model" {
		t.Fatalf("event chat salah: %+v", events[1])
	}
}
