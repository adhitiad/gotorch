package polyglot_test

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"math/rand"
	"net"
	"os"
	"path/filepath"
	"sort"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/adapterproto"
	"github.com/adhitiad/gotorch/src/compute"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/gateway"
	"github.com/adhitiad/gotorch/src/polyglot"
	"github.com/adhitiad/gotorch/src/registry"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

type conformanceWorker struct {
	addr     string
	hangSeen chan struct{}
}

func startConformanceWorker(t testing.TB, mutate ...func(*adapterproto.ServerOptions)) *conformanceWorker {
	t.Helper()
	worker := &conformanceWorker{hangSeen: make(chan struct{}, 1)}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	decodeF32 := func(p adapterproto.TensorPayload) ([]float32, int64, int64) {
		rows, cols := p.Meta.Shape[0], p.Meta.Shape[1]
		values := make([]float32, rows*cols)
		for i := range values {
			values[i] = math.Float32frombits(binary.LittleEndian.Uint32(p.Data[i*4:]))
		}
		return values, rows, cols
	}
	gatewayAuth := gateway.StaticTokenAuthenticator{Tokens: map[string]gateway.WorkerIdentity{
		"secret-token": {ID: "worker-1"},
	}}
	serverOpts := adapterproto.ServerOptions{
		Advertisement: polyglot.Advertisement{
			AdapterID:             "conformance-worker",
			Language:              polyglot.LanguageRust,
			ProtocolVersion:       polyglot.ProtocolVersion,
			ImplementationVersion: "1.0.0",
			Operations: []polyglot.OperationCapability{
				{Name: "tensor.echo", Level: polyglot.IntegrationOptional},
				{Name: "tensor.hang", Level: polyglot.IntegrationOptional},
				{Name: compute.RemoteMatMulOperation, Level: polyglot.IntegrationOptional},
			},
		},
		Authenticator: func(ctx context.Context, credential string) (string, error) {
			identity, err := gatewayAuth.Authenticate(ctx, credential)
			return identity.ID, err
		},
		Handlers: map[string]adapterproto.Handler{
			"tensor.echo": func(_ context.Context, call *adapterproto.Call) ([]adapterproto.TensorPayload, error) {
				out := make([]adapterproto.TensorPayload, len(call.Inputs))
				for i, input := range call.Inputs {
					data := append([]byte(nil), input.Data...)
					out[i] = adapterproto.TensorPayload{Meta: input.Meta, Data: data}
				}
				return out, nil
			},
			"tensor.hang": func(ctx context.Context, _ *adapterproto.Call) ([]adapterproto.TensorPayload, error) {
				select {
				case worker.hangSeen <- struct{}{}:
				default:
				}
				<-ctx.Done()
				return nil, ctx.Err()
			},
			compute.RemoteMatMulOperation: func(_ context.Context, call *adapterproto.Call) ([]adapterproto.TensorPayload, error) {
				a, m, k := decodeF32(call.Inputs[0])
				b, _, n := decodeF32(call.Inputs[1])
				out := make([]float32, m*n)
				for i := int64(0); i < m; i++ {
					for kk := int64(0); kk < k; kk++ {
						aik := a[i*k+kk]
						for j := int64(0); j < n; j++ {
							out[i*n+j] += aik * b[kk*n+j]
						}
					}
				}
				data := make([]byte, len(out)*4)
				for i, value := range out {
					binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(value))
				}
				return []adapterproto.TensorPayload{{
					Meta: adapterproto.TensorMeta{Shape: []int64{m, n}, DType: "float32", Layout: "contiguous"},
					Data: data,
				}}, nil
			},
		},
	}
	for _, mutate := range mutate {
		mutate(&serverOpts)
	}
	server, err := adapterproto.NewServer(serverOpts)
	if err != nil {
		_ = ln.Close()
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(func() {
		cancel()
		_ = ln.Close()
	})
	go func() { _ = server.Serve(ctx, ln) }()
	worker.addr = ln.Addr().String()
	return worker
}

func conformanceClient(t testing.TB, worker *conformanceWorker, required string, mutate ...func(*adapterproto.ClientOptions)) *adapterproto.Client {
	t.Helper()
	opts := adapterproto.ClientOptions{
		Dial: func(ctx context.Context) (net.Conn, error) {
			var dialer net.Dialer
			conn, err := dialer.DialContext(ctx, "tcp", worker.addr)
			if err != nil {
				return nil, err
			}
			// NODELAY untuk pengukuran latensi loopback: tanpa itu
			// Nagle+delayed-ACK mendistorsi panggilan kecil.
			if tc, ok := conn.(interface{ SetNoDelay(bool) error }); ok {
				_ = tc.SetNoDelay(true)
			}
			return conn, nil
		},
		Credential: "secret-token",
		Host: polyglot.HostRequirements{
			ProtocolVersions:   []int{polyglot.ProtocolVersion},
			RequiredOperations: []string{required},
			Fallback:           polyglot.FallbackPureGo,
		},
		Retry: adapterproto.RetryPolicy{MaxAttempts: 1},
	}
	for _, mutate := range mutate {
		mutate(&opts)
	}
	client, err := adapterproto.NewClient(opts)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = client.Close(context.Background()) })
	return client
}

func conformanceArg(t testing.TB, values []float32, rows, cols int64, output bool) compute.Argument {
	t.Helper()
	sh, err := shape.New(rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	meta, err := tensor.NewMetadata(dtype.Float32, sh)
	if err != nil {
		t.Fatal(err)
	}
	size, err := meta.RequiredBytes()
	if err != nil {
		t.Fatal(err)
	}
	backing, err := storage.NewHeapAllocator().Allocate(context.Background(), size)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = backing.Release() })
	arg := compute.Argument{Metadata: meta, Storage: backing}
	if !output {
		data := make([]byte, len(values)*4)
		for i, value := range values {
			binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(value))
		}
		if _, err := backing.WriteAt(data, 0); err != nil {
			t.Fatal(err)
		}
	}
	return arg
}

func conformanceReadFloats(t testing.TB, arg compute.Argument, count int) []float32 {
	t.Helper()
	out := make([]float32, count)
	buf := make([]byte, 4)
	for i := range out {
		if _, err := arg.Storage.ReadAt(buf, arg.Offset+int64(i*4)); err != nil {
			t.Fatal(err)
		}
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(buf))
	}
	return out
}

func TestConformanceEndToEndChain(t *testing.T) {
	// Artefak Python ter-resolve dan terimpor.
	manifest := loadConformanceFixtureManifest(t)
	root := t.TempDir()
	provider, err := registry.NewLocalProvider(root, registry.DefaultLimits())
	if err != nil {
		t.Fatal(err)
	}
	res, err := provider.ImportLocalManifest(context.Background(), conformanceFixtureDir, manifest, registry.ImportPolicy{
		MaxFiles: 10, MaxFileBytes: 1 << 20, MaxTotalBytes: 1 << 20,
	})
	if err != nil {
		t.Fatalf("import fixture through registry: %v", err)
	}
	if res.Entry.Manifest != registry.ModelManifestFileName {
		t.Fatalf("published manifest pointer = %q", res.Entry.Manifest)
	}
	storedData, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(res.Entry.Directory), res.Entry.Manifest))
	if err != nil {
		t.Fatal(err)
	}
	stored, err := registry.ParseModelManifest(storedData, registry.MaxManifestFileBytes)
	if err != nil {
		t.Fatal(err)
	}
	if result, err := registry.ResolveManifest(stored, conformanceCaps()); err != nil || result.Status != registry.ResolutionCompatible {
		t.Fatalf("stored manifest resolution = %v (%v)", result, err)
	}

	// Backend remote mengeksekusi matmul dan cocok dengan referensi.
	worker := startConformanceWorker(t)
	backend, err := compute.NewRemoteBackend("conformance-remote", conformanceClient(t, worker, compute.RemoteMatMulOperation), compute.NewReferenceCPUBackend())
	if err != nil {
		t.Fatal(err)
	}
	const n = 32
	rng := rand.New(rand.NewSource(99))
	aVals := make([]float32, n*n)
	bVals := make([]float32, n*n)
	for i := range aVals {
		aVals[i] = rng.Float32()*2 - 1
		bVals[i] = rng.Float32()*2 - 1
	}
	a := conformanceArg(t, aVals, n, n, false)
	b := conformanceArg(t, bVals, n, n, false)
	got := conformanceArg(t, nil, n, n, true)
	want := conformanceArg(t, nil, n, n, true)
	spec := compute.KernelSpec{Operation: compute.OpMatMul, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	call := compute.Invocation{Inputs: []compute.Argument{a, b}, Outputs: []compute.Argument{got}}
	if err := compute.Run(context.Background(), backend, spec, call); err != nil {
		t.Fatalf("remote backend call: %v", err)
	}
	wantCall := compute.Invocation{Inputs: []compute.Argument{a, b}, Outputs: []compute.Argument{want}}
	if err := compute.Run(context.Background(), compute.NewReferenceCPUBackend(), spec, wantCall); err != nil {
		t.Fatal(err)
	}
	tol, ok := compute.DefaultTolerance(compute.OpMatMul, dtype.Float32)
	if !ok {
		t.Fatal("missing matmul tolerance")
	}
	gotVals := conformanceReadFloats(t, got, n*n)
	wantVals := conformanceReadFloats(t, want, n*n)
	for i := range wantVals {
		if !tol.Close(float64(gotVals[i]), float64(wantVals[i])) {
			t.Fatalf("index %d: remote=%g reference=%g tol=%+v", i, gotVals[i], wantVals[i], tol)
		}
	}
}

func TestConformanceCancellationReleasesCall(t *testing.T) {
	worker := startConformanceWorker(t)
	client := conformanceClient(t, worker, "tensor.hang")
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() {
		_, err := client.Call(ctx, "conf-hang", "tensor.hang", nil)
		done <- err
	}()
	select {
	case <-worker.hangSeen:
	case <-time.After(5 * time.Second):
		t.Fatal("hang handler never started")
	}
	cancel()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled call error = %v, want context.Canceled", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("cancelled call did not return")
	}
	// Connection tetap dapat dipakai untuk panggilan berikutnya.
	if _, err := client.Call(context.Background(), "conf-after", "tensor.echo", []adapterproto.TensorPayload{{
		Meta: adapterproto.TensorMeta{Shape: []int64{1}, DType: "float32"},
		Data: []byte{0, 0, 0, 0},
	}}); err != nil {
		t.Fatalf("call after cancellation: %v", err)
	}
}

// TestConformancePerfEvidence adalah pengukuran opt-in (env
// GOTORCH_POLYGLOT_PERF=1) yang melaporkan persentil latensi dan
// biaya cold start tanpa assertion waktu dinding yang flaky di CI.
// Angka yang tercatat di audit T24.7 berasal dari menjalankan test ini.
func TestConformancePerfEvidence(t *testing.T) {
	if os.Getenv("GOTORCH_POLYGLOT_PERF") == "" {
		t.Skip("set GOTORCH_POLYGLOT_PERF=1 to measure percentiles and cold start")
	}
	worker := startConformanceWorker(t)
	payload := adapterproto.TensorPayload{
		Meta: adapterproto.TensorMeta{Shape: []int64{1}, DType: "float32"},
		Data: make([]byte, 4),
	}
	// Cold start: connect baru + panggilan pertama.
	coldClient := conformanceClient(t, worker, "tensor.echo")
	start := time.Now()
	if err := coldClient.Connect(context.Background()); err != nil {
		t.Fatal(err)
	}
	if _, err := coldClient.Call(context.Background(), "cold-1", "tensor.echo", []adapterproto.TensorPayload{payload}); err != nil {
		t.Fatal(err)
	}
	cold := time.Since(start)

	client := conformanceClient(t, worker, "tensor.echo")
	latencies := make([]time.Duration, 0, 200)
	batchStart := time.Now()
	for i := 0; i < 200; i++ {
		callStart := time.Now()
		if _, err := client.Call(context.Background(), "", "tensor.echo", []adapterproto.TensorPayload{payload}); err != nil {
			t.Fatal(err)
		}
		latencies = append(latencies, time.Since(callStart))
	}
	batchTotal := time.Since(batchStart)
	sort.Slice(latencies, func(i, j int) bool { return latencies[i] < latencies[j] })
	pct := func(p float64) time.Duration {
		idx := int(p / 100 * float64(len(latencies)-1))
		return latencies[idx]
	}
	t.Logf("cold start (connect+first call): %s", cold)
	t.Logf("echo call latency over 200 calls (batch total %s, mean %s): p50=%s p95=%s p99=%s max=%s",
		batchTotal, batchTotal/200, pct(50), pct(95), pct(99), latencies[len(latencies)-1])
	if _, err := workerAddrOf(worker); err != nil {
		t.Fatal(err)
	}
}

func workerAddrOf(w *conformanceWorker) (string, error) {
	if w.addr == "" {
		return "", errs.ErrInvalidArgument
	}
	return w.addr, nil
}

func BenchmarkConformanceEchoSmall(b *testing.B) {
	worker := startConformanceWorker(b)
	client := conformanceClient(b, worker, "tensor.echo")
	payload := adapterproto.TensorPayload{
		Meta: adapterproto.TensorMeta{Shape: []int64{3}, DType: "float32"},
		Data: make([]byte, 12),
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := client.Call(context.Background(), "", "tensor.echo", []adapterproto.TensorPayload{payload}); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkConformanceEchoLarge(b *testing.B) {
	worker := startConformanceWorker(b)
	client := conformanceClient(b, worker, "tensor.echo")
	payload := adapterproto.TensorPayload{
		Meta: adapterproto.TensorMeta{Shape: []int64{262144}, DType: "float32"},
		Data: make([]byte, 262144*4),
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := client.Call(context.Background(), "", "tensor.echo", []adapterproto.TensorPayload{payload}); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkConformanceHandshake(b *testing.B) {
	worker := startConformanceWorker(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		client := conformanceClient(b, worker, "tensor.echo")
		if err := client.Connect(context.Background()); err != nil {
			b.Fatal(err)
		}
		if err := client.Close(context.Background()); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkConformanceConcurrentEcho(b *testing.B) {
	worker := startConformanceWorker(b, func(opts *adapterproto.ServerOptions) {
		opts.Limits.MaxConcurrentCalls = 64
	})
	client := conformanceClient(b, worker, "tensor.echo", func(opts *adapterproto.ClientOptions) {
		opts.Limits.MaxPendingCalls = 256
	})
	payload := adapterproto.TensorPayload{
		Meta: adapterproto.TensorMeta{Shape: []int64{3}, DType: "float32"},
		Data: make([]byte, 12),
	}
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			if _, err := client.Call(context.Background(), "", "tensor.echo", []adapterproto.TensorPayload{payload}); err != nil {
				b.Error(err)
				return
			}
		}
	})
}
