package adapterproto_test

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"net"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/adapterproto"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/gateway"
	"github.com/adhitiad/gotorch/src/polyglot"
)

type testWorker struct {
	addr      string
	cancel    context.CancelFunc
	addCalls  atomic.Int32
	panicOnce atomic.Bool
	hangSeen  chan struct{}
	hangDone  chan struct{}

	mu           sync.Mutex
	lastTenant   string
	lastCorr     string
	lastIdentity string
}

func (w *testWorker) recordCall(call *adapterproto.Call) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.lastTenant = call.TenantID
	w.lastCorr = call.CorrelationID
	w.lastIdentity = call.WorkerIdentity
}

func (w *testWorker) lastCall() (tenant, corr, identity string) {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.lastTenant, w.lastCorr, w.lastIdentity
}

func f32Payload(values ...float32) adapterproto.TensorPayload {
	data := make([]byte, 4*len(values))
	for i, value := range values {
		binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(value))
	}
	return adapterproto.TensorPayload{
		Meta: adapterproto.TensorMeta{Shape: []int64{int64(len(values))}, DType: "float32", Layout: "contiguous"},
		Data: data,
	}
}

func payloadFloats(t *testing.T, payload adapterproto.TensorPayload) []float32 {
	t.Helper()
	if len(payload.Data)%4 != 0 {
		t.Fatalf("payload data %d bytes is not float32 aligned", len(payload.Data))
	}
	out := make([]float32, len(payload.Data)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(payload.Data[i*4:]))
	}
	return out
}

func startTestWorker(t *testing.T, mutate func(*adapterproto.ServerOptions)) *testWorker {
	t.Helper()
	worker := &testWorker{hangSeen: make(chan struct{}, 1), hangDone: make(chan struct{}, 1)}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	opts := adapterproto.ServerOptions{
		Advertisement: polyglot.Advertisement{
			AdapterID:             "test-worker-1",
			Language:              polyglot.LanguageRust,
			ProtocolVersion:       polyglot.ProtocolVersion,
			ImplementationVersion: "1.0.0",
			Operations: []polyglot.OperationCapability{
				{Name: "tensor.add.f32", Level: polyglot.IntegrationOptional},
				{Name: "tensor.hang", Level: polyglot.IntegrationOptional},
			},
		},
		Handlers: map[string]adapterproto.Handler{
			"tensor.add.f32": func(_ context.Context, call *adapterproto.Call) ([]adapterproto.TensorPayload, error) {
				worker.addCalls.Add(1)
				worker.recordCall(call)
				if worker.panicOnce.Swap(false) {
					panic("worker boom")
				}
				if len(call.Inputs) != 2 {
					return nil, errors.New("need two inputs")
				}
				a := payloadFloats(t, call.Inputs[0])
				b := payloadFloats(t, call.Inputs[1])
				if len(a) != len(b) {
					return nil, errors.New("shape mismatch")
				}
				sum := make([]float32, len(a))
				for i := range a {
					sum[i] = a[i] + b[i]
				}
				return []adapterproto.TensorPayload{f32Payload(sum...)}, nil
			},
			"tensor.hang": func(ctx context.Context, _ *adapterproto.Call) ([]adapterproto.TensorPayload, error) {
				select {
				case worker.hangSeen <- struct{}{}:
				default:
				}
				<-ctx.Done()
				select {
				case worker.hangDone <- struct{}{}:
				default:
				}
				return nil, ctx.Err()
			},
		},
	}
	// Pengikat ke batas kepercayaan gateway yang ada: token statis
	// gateway diverifikasi di sini, protokol hanya menerima identitas.
	gatewayAuth := gateway.StaticTokenAuthenticator{Tokens: map[string]gateway.WorkerIdentity{
		"secret-token": {ID: "worker-1"},
	}}
	opts.Authenticator = func(ctx context.Context, credential string) (string, error) {
		identity, err := gatewayAuth.Authenticate(ctx, credential)
		return identity.ID, err
	}
	if mutate != nil {
		mutate(&opts)
	}
	server, err := adapterproto.NewServer(opts)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	worker.cancel = func() {
		cancel()
		_ = ln.Close()
	}
	worker.addr = ln.Addr().String()
	go func() { _ = server.Serve(ctx, ln) }()
	t.Cleanup(worker.cancel)
	return worker
}

func testClient(t *testing.T, worker *testWorker, mutate func(*adapterproto.ClientOptions)) *adapterproto.Client {
	t.Helper()
	opts := adapterproto.ClientOptions{
		Dial: func(ctx context.Context) (net.Conn, error) {
			var dialer net.Dialer
			return dialer.DialContext(ctx, "tcp", worker.addr)
		},
		Credential: "secret-token",
		Host: polyglot.HostRequirements{
			ProtocolVersions:   []int{polyglot.ProtocolVersion},
			RequiredOperations: []string{"tensor.add.f32"},
			Fallback:           polyglot.FallbackPureGo,
		},
	}
	if mutate != nil {
		mutate(&opts)
	}
	client, err := adapterproto.NewClient(opts)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = client.Close(context.Background()) })
	return client
}

func TestCallExecutesDeclaredOperation(t *testing.T) {
	worker := startTestWorker(t, nil)
	client := testClient(t, worker, nil)
	ctx := context.Background()
	out, err := client.Call(ctx, "add-1", "tensor.add.f32", []adapterproto.TensorPayload{f32Payload(1, 2, 3), f32Payload(10, 20, 30)})
	if err != nil {
		t.Fatalf("Call: %v", err)
	}
	if len(out) != 1 {
		t.Fatalf("outputs = %d, want 1", len(out))
	}
	got := payloadFloats(t, out[0])
	want := []float32{11, 22, 33}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("sum[%d] = %v, want %v (all %v)", i, got[i], want[i], got)
		}
	}
	if client.Identity() != "worker-1" {
		t.Errorf("authenticated identity = %q, want worker-1 from gateway authenticator", client.Identity())
	}
	if client.Advertisement().AdapterID != "test-worker-1" {
		t.Errorf("negotiated advertisement = %+v", client.Advertisement())
	}
}

func TestCallIdempotentReplayDoesNotReexecute(t *testing.T) {
	worker := startTestWorker(t, nil)
	client := testClient(t, worker, nil)
	ctx := context.Background()
	inputs := []adapterproto.TensorPayload{f32Payload(1), f32Payload(2)}
	for i := 0; i < 2; i++ {
		out, err := client.Call(ctx, "same-request", "tensor.add.f32", inputs)
		if err != nil {
			t.Fatalf("call %d: %v", i, err)
		}
		if got := payloadFloats(t, out[0])[0]; got != 3 {
			t.Fatalf("call %d result = %v, want 3", i, got)
		}
	}
	if got := worker.addCalls.Load(); got != 1 {
		t.Fatalf("handler executions = %d, want 1 (second call must hit the idempotency cache)", got)
	}
}

func TestCallUnauthorizedCredentialRejected(t *testing.T) {
	worker := startTestWorker(t, nil)
	client := testClient(t, worker, func(opts *adapterproto.ClientOptions) { opts.Credential = "wrong" })
	err := client.Connect(context.Background())
	if !errors.Is(err, adapterproto.ErrUnauthorized) {
		t.Fatalf("Connect error = %v, want ErrUnauthorized", err)
	}
	if got := worker.addCalls.Load(); got != 0 {
		t.Fatalf("handler executed %d times despite failed authentication", got)
	}
}

func TestCallNilAuthenticatorRejectsHandshake(t *testing.T) {
	worker := startTestWorker(t, func(opts *adapterproto.ServerOptions) { opts.Authenticator = nil })
	client := testClient(t, worker, nil)
	if err := client.Connect(context.Background()); !errors.Is(err, adapterproto.ErrUnauthorized) {
		t.Fatalf("Connect error = %v, want ErrUnauthorized for server without authenticator", err)
	}
}

func TestCallNegotiationIncompatible(t *testing.T) {
	worker := startTestWorker(t, nil)
	client := testClient(t, worker, func(opts *adapterproto.ClientOptions) {
		opts.Host.RequiredOperations = []string{"tensor.missing"}
	})
	err := client.Connect(context.Background())
	if !errors.Is(err, adapterproto.ErrNegotiationIncompatible) {
		t.Fatalf("Connect error = %v, want ErrNegotiationIncompatible", err)
	}
}

func TestCallUnsupportedOperationFailsLocally(t *testing.T) {
	worker := startTestWorker(t, nil)
	client := testClient(t, worker, nil)
	_, err := client.Call(context.Background(), "bad-op", "tensor.unknown", []adapterproto.TensorPayload{f32Payload(1)})
	if !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("Call error = %v, want ErrUnsupportedOperation", err)
	}
	if got := worker.addCalls.Load(); got != 0 {
		t.Fatalf("handler executed %d times for unadvertised operation", got)
	}
}

func TestCallCancellationReachesHandler(t *testing.T) {
	worker := startTestWorker(t, nil)
	client := testClient(t, worker, func(opts *adapterproto.ClientOptions) {
		opts.Host.RequiredOperations = []string{"tensor.hang"}
	})
	ctx, cancel := context.WithCancel(context.Background())
	result := make(chan error, 1)
	go func() {
		_, err := client.Call(ctx, "hang-1", "tensor.hang", nil)
		result <- err
	}()
	select {
	case <-worker.hangSeen:
	case <-time.After(5 * time.Second):
		t.Fatal("handler never started")
	}
	cancel()
	select {
	case err := <-result:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled Call error = %v, want context.Canceled", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Call did not return after cancellation")
	}
	select {
	case <-worker.hangDone:
	case <-time.After(5 * time.Second):
		t.Fatal("handler did not observe cancellation")
	}
}

func TestCallTimeout(t *testing.T) {
	worker := startTestWorker(t, nil)
	client := testClient(t, worker, func(opts *adapterproto.ClientOptions) {
		opts.Host.RequiredOperations = []string{"tensor.hang"}
	})
	ctx, cancel := context.WithTimeout(context.Background(), 150*time.Millisecond)
	defer cancel()
	_, err := client.Call(ctx, "hang-timeout", "tensor.hang", nil)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("timed-out Call error = %v, want context.DeadlineExceeded", err)
	}
}

func TestCallOversizedPayloadRejectedLocally(t *testing.T) {
	worker := startTestWorker(t, nil)
	client := testClient(t, worker, func(opts *adapterproto.ClientOptions) {
		opts.Limits.MaxPayloadBytes = 32
		opts.Limits.MaxChunkBytes = 32
	})
	_, err := client.Call(context.Background(), "big-1", "tensor.add.f32", []adapterproto.TensorPayload{f32Payload(make([]float32, 100)...), f32Payload(1)})
	if !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("oversized Call error = %v, want ErrResourceExhausted", err)
	}
	if got := worker.addCalls.Load(); got != 0 {
		t.Fatalf("handler executed %d times for oversized payload", got)
	}
}

func TestCallChunkedLargePayload(t *testing.T) {
	worker := startTestWorker(t, func(opts *adapterproto.ServerOptions) {
		opts.Limits.MaxChunkBytes = 64 << 10
	})
	client := testClient(t, worker, func(opts *adapterproto.ClientOptions) {
		opts.Limits.MaxChunkBytes = 64 << 10
	})
	n := 100000
	a := make([]float32, n)
	b := make([]float32, n)
	for i := range a {
		a[i] = float32(i)
		b[i] = 1
	}
	out, err := client.Call(context.Background(), "chunked-1", "tensor.add.f32", []adapterproto.TensorPayload{f32Payload(a...), f32Payload(b...)})
	if err != nil {
		t.Fatalf("chunked Call: %v", err)
	}
	got := payloadFloats(t, out[0])
	if len(got) != n || got[0] != 1 || got[n-1] != float32(n) {
		t.Fatalf("chunked result mismatch: len=%d first=%v last=%v", len(got), got[0], got[len(got)-1])
	}
	if calls := worker.addCalls.Load(); calls != 1 {
		t.Fatalf("handler executions = %d, want 1", calls)
	}
}
