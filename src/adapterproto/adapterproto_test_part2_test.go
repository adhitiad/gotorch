package adapterproto_test

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/adapterproto"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/gateway"
	"github.com/adhitiad/gotorch/src/observability"
)

func TestConcurrentConnectSingleConnection(t *testing.T) {
	worker := startTestWorker(t, nil)
	client := testClient(t, worker, nil)
	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			errs <- client.Connect(context.Background())
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			t.Fatalf("concurrent Connect: %v", err)
		}
	}
	out, err := client.Call(context.Background(), "after-concurrent", "tensor.add.f32", []adapterproto.TensorPayload{f32Payload(2), f32Payload(3)})
	if err != nil {
		t.Fatalf("Call after concurrent Connect: %v", err)
	}
	if got := payloadFloats(t, out[0])[0]; got != 5 {
		t.Fatalf("result = %v, want 5", got)
	}
}

func TestTenantCorrelationAndIdentityPropagation(t *testing.T) {
	worker := startTestWorker(t, nil)
	client := testClient(t, worker, nil)
	ctx, err := observability.WithCorrelation(context.Background(), observability.Correlation{
		TenantID: "tenant-a", CorrelationID: "corr-42",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := client.Call(ctx, "prop-1", "tensor.add.f32", []adapterproto.TensorPayload{f32Payload(1), f32Payload(2)}); err != nil {
		t.Fatalf("Call: %v", err)
	}
	tenant, corr, identity := worker.lastCall()
	if tenant != "tenant-a" || corr != "corr-42" || identity != "worker-1" {
		t.Fatalf("handler saw tenant=%q corr=%q identity=%q, want tenant-a/corr-42/worker-1", tenant, corr, identity)
	}

	// Tenant ID sah menurut identity.TenantID (mengandung '/', spasi
	// internal, dan huruf non-ASCII) juga harus berpropagasi.
	unicodeCtx, err := observability.WithCorrelation(context.Background(), observability.Correlation{
		TenantID: "tenant/a prédio", CorrelationID: "corr-43",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := client.Call(unicodeCtx, "prop-2", "tensor.add.f32", []adapterproto.TensorPayload{f32Payload(1), f32Payload(2)}); err != nil {
		t.Fatalf("call with unicode tenant: %v", err)
	}
	tenant, corr, _ = worker.lastCall()
	if tenant != "tenant/a prédio" || corr != "corr-43" {
		t.Fatalf("handler saw tenant=%q corr=%q, want unicode tenant propagated", tenant, corr)
	}
}

func TestCacheIsolationAcrossIdentitiesAndTenants(t *testing.T) {
	worker := startTestWorker(t, func(opts *adapterproto.ServerOptions) {
		auth := gateway.StaticTokenAuthenticator{Tokens: map[string]gateway.WorkerIdentity{
			"secret-token": {ID: "worker-1"},
			"second-token": {ID: "worker-2"},
		}}
		opts.Authenticator = func(ctx context.Context, credential string) (string, error) {
			identity, err := auth.Authenticate(ctx, credential)
			return identity.ID, err
		}
	})
	clientOne := testClient(t, worker, nil)
	clientTwo := testClient(t, worker, func(opts *adapterproto.ClientOptions) { opts.Credential = "second-token" })
	inputs := []adapterproto.TensorPayload{f32Payload(1), f32Payload(2)}
	ctx := context.Background()
	if _, err := clientOne.Call(ctx, "shared-1", "tensor.add.f32", inputs); err != nil {
		t.Fatal(err)
	}
	if _, err := clientTwo.Call(ctx, "shared-1", "tensor.add.f32", inputs); err != nil {
		t.Fatal(err)
	}
	if got := worker.addCalls.Load(); got != 2 {
		t.Fatalf("handler executions = %d, want 2 (no cache sharing across authenticated identities)", got)
	}
	// Replay oleh principal yang sama tetap menjadi cache hit.
	if _, err := clientOne.Call(ctx, "shared-1", "tensor.add.f32", inputs); err != nil {
		t.Fatal(err)
	}
	if got := worker.addCalls.Load(); got != 2 {
		t.Fatalf("handler executions = %d after same-identity replay, want 2", got)
	}
	// Tenant berbeda adalah principal cache yang berbeda.
	tenantCtx, err := observability.WithCorrelation(ctx, observability.Correlation{TenantID: "tenant-b"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := clientOne.Call(tenantCtx, "shared-1", "tensor.add.f32", inputs); err != nil {
		t.Fatal(err)
	}
	if got := worker.addCalls.Load(); got != 3 {
		t.Fatalf("handler executions = %d after tenant change, want 3 (tenant-scoped cache)", got)
	}
}

func TestPendingCallLimitRejectsOverflow(t *testing.T) {
	worker := startTestWorker(t, nil)
	client := testClient(t, worker, func(opts *adapterproto.ClientOptions) {
		opts.Host.RequiredOperations = []string{"tensor.hang"}
		opts.Limits.MaxPendingCalls = 1
	})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() {
		_, err := client.Call(ctx, "hang-first", "tensor.hang", nil)
		done <- err
	}()
	select {
	case <-worker.hangSeen:
	case <-time.After(5 * time.Second):
		t.Fatal("first handler never started")
	}
	_, err := client.Call(context.Background(), "hang-second", "tensor.hang", nil)
	if !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("second pending call error = %v, want ErrResourceExhausted", err)
	}
	cancel()
	if err := <-done; !errors.Is(err, context.Canceled) {
		t.Fatalf("first call after cancel = %v, want context.Canceled", err)
	}
}

func TestCredentialNotEchoedInAuthError(t *testing.T) {
	worker := startTestWorker(t, nil)
	const wrongSecret = "super-secret-wrong-value"
	client := testClient(t, worker, func(opts *adapterproto.ClientOptions) { opts.Credential = wrongSecret })
	err := client.Connect(context.Background())
	if err == nil {
		t.Fatal("wrong credential must fail handshake")
	}
	if strings.Contains(err.Error(), wrongSecret) {
		t.Fatalf("handshake error leaks the credential: %v", err)
	}
}

func TestHandlerPanicIsContained(t *testing.T) {
	worker := startTestWorker(t, nil)
	worker.panicOnce.Store(true)
	client := testClient(t, worker, nil)
	inputs := []adapterproto.TensorPayload{f32Payload(1), f32Payload(2)}
	_, err := client.Call(context.Background(), "panic-1", "tensor.add.f32", inputs)
	if err == nil {
		t.Fatal("panicking handler must produce an error frame, not a crash")
	}
	var protoErr *adapterproto.Error
	if !errors.As(err, &protoErr) || protoErr.Code != adapterproto.CodeHandlerError {
		t.Fatalf("panic error = %v, want handler-error", err)
	}
	// Server tetap hidup dan melayani panggilan berikutnya.
	out, err := client.Call(context.Background(), "panic-2", "tensor.add.f32", inputs)
	if err != nil {
		t.Fatalf("call after handler panic: %v", err)
	}
	if got := payloadFloats(t, out[0])[0]; got != 3 {
		t.Fatalf("result after panic = %v, want 3", got)
	}
}

func TestAuthenticatorPanicIsContained(t *testing.T) {
	worker := startTestWorker(t, func(opts *adapterproto.ServerOptions) {
		opts.Authenticator = func(context.Context, string) (string, error) {
			panic("auth boom")
		}
	})
	client := testClient(t, worker, nil)
	if err := client.Connect(context.Background()); !errors.Is(err, adapterproto.ErrUnauthorized) {
		t.Fatalf("Connect with panicking authenticator = %v, want ErrUnauthorized", err)
	}
}

func TestCloseIsGracefulAndIdempotent(t *testing.T) {
	worker := startTestWorker(t, nil)
	client := testClient(t, worker, nil)
	if _, err := client.Call(context.Background(), "before-close", "tensor.add.f32", []adapterproto.TensorPayload{f32Payload(1), f32Payload(2)}); err != nil {
		t.Fatalf("Call: %v", err)
	}
	if err := client.Close(context.Background()); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := client.Close(context.Background()); err != nil {
		t.Fatalf("second Close: %v", err)
	}
}
