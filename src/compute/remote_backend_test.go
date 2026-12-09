package compute

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"math/rand"
	"net"
	"os"
	"os/exec"
	"sync/atomic"
	"testing"

	"github.com/adhitiad/gotorch/src/adapterproto"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/polyglot"
	"github.com/adhitiad/gotorch/src/shape"
	"github.com/adhitiad/gotorch/src/storage"
	"github.com/adhitiad/gotorch/src/tensor"
)

func matMulF32Handler(calls *atomic.Int32, fail bool) adapterproto.Handler {
	return func(_ context.Context, call *adapterproto.Call) ([]adapterproto.TensorPayload, error) {
		calls.Add(1)
		if fail {
			return nil, errors.New("worker boom")
		}
		if len(call.Inputs) != 2 {
			return nil, errors.New("need two inputs")
		}
		decode := func(p adapterproto.TensorPayload) ([]float32, int64, int64) {
			rows, cols := p.Meta.Shape[0], p.Meta.Shape[1]
			values := make([]float32, rows*cols)
			for i := range values {
				values[i] = math.Float32frombits(binary.LittleEndian.Uint32(p.Data[i*4:]))
			}
			return values, rows, cols
		}
		a, m, k := decode(call.Inputs[0])
		b, k2, n := decode(call.Inputs[1])
		if k != k2 {
			return nil, errors.New("inner dimension mismatch")
		}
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
	}
}

func matMulF64Handler(calls *atomic.Int32, fail bool) adapterproto.Handler {
	return func(_ context.Context, call *adapterproto.Call) ([]adapterproto.TensorPayload, error) {
		calls.Add(1)
		if fail {
			return nil, errors.New("worker boom")
		}
		if len(call.Inputs) != 2 {
			return nil, errors.New("need two inputs")
		}
		decode := func(p adapterproto.TensorPayload) ([]float64, int64, int64) {
			rows, cols := p.Meta.Shape[0], p.Meta.Shape[1]
			values := make([]float64, rows*cols)
			for i := range values {
				values[i] = math.Float64frombits(binary.LittleEndian.Uint64(p.Data[i*8:]))
			}
			return values, rows, cols
		}
		a, m, k := decode(call.Inputs[0])
		b, k2, n := decode(call.Inputs[1])
		if k != k2 {
			return nil, errors.New("inner dimension mismatch")
		}
		out := make([]float64, m*n)
		for i := int64(0); i < m; i++ {
			for kk := int64(0); kk < k; kk++ {
				aik := a[i*k+kk]
				for j := int64(0); j < n; j++ {
					out[i*n+j] += aik * b[kk*n+j]
				}
			}
		}
		data := make([]byte, len(out)*8)
		for i, value := range out {
			binary.LittleEndian.PutUint64(data[i*8:], math.Float64bits(value))
		}
		return []adapterproto.TensorPayload{{
			Meta: adapterproto.TensorMeta{Shape: []int64{m, n}, DType: "float64", Layout: "contiguous"},
			Data: data,
		}}, nil
	}
}

func startMatMulWorker(t testing.TB, fail bool) (string, *atomic.Int32) {
	t.Helper()
	calls := &atomic.Int32{}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	server, err := adapterproto.NewServer(adapterproto.ServerOptions{
		// Worker uji ini adalah pengganda protokol untuk worker proses
		// eksternal (Rust pada T24.5): ia berbicara wire protocol yang
		// sama dan mengiklankan diri sebagai adapter eksternal, karena
		// negosiasi polyglot memang menolak bahasa Go untuk adapter.
		Advertisement: polyglot.Advertisement{
			AdapterID:             "go-matmul-worker",
			Language:              polyglot.LanguageRust,
			ProtocolVersion:       polyglot.ProtocolVersion,
			ImplementationVersion: "1.0.0",
			Operations: []polyglot.OperationCapability{
				{Name: RemoteMatMulOperation, Level: polyglot.IntegrationOptional},
				{Name: RemoteMatMulF64Operation, Level: polyglot.IntegrationOptional},
			},
		},
		Authenticator: func(_ context.Context, credential string) (string, error) {
			if credential != "secret" {
				return "", errors.New("bad credential")
			}
			return "worker-1", nil
		},
		Handlers: map[string]adapterproto.Handler{
			RemoteMatMulOperation:    matMulF32Handler(calls, fail),
			RemoteMatMulF64Operation: matMulF64Handler(calls, fail),
		},
	})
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
	return ln.Addr().String(), calls
}

func remoteMatMulClient(t testing.TB, addr string) *adapterproto.Client {
	t.Helper()
	client, err := adapterproto.NewClient(adapterproto.ClientOptions{
		Dial: func(ctx context.Context) (net.Conn, error) {
			var dialer net.Dialer
			return dialer.DialContext(ctx, "tcp", addr)
		},
		Credential: "secret",
		Host: polyglot.HostRequirements{
			ProtocolVersions:   []int{polyglot.ProtocolVersion},
			RequiredOperations: []string{RemoteMatMulOperation, RemoteMatMulF64Operation},
			Fallback:           polyglot.FallbackPureGo,
		},
		Retry: adapterproto.RetryPolicy{MaxAttempts: 1},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = client.Close(context.Background()) })
	return client
}

func remoteMatrixArg(t testing.TB, values []float64, rows, cols int64, output bool) Argument {
	t.Helper()
	return remoteMatrixArgDType(t, values, rows, cols, output, dtype.Float32)
}

func remoteMatrixArgDType(t testing.TB, values []float64, rows, cols int64, output bool, elementType dtype.DType) Argument {
	t.Helper()
	sh, err := shape.New(rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	meta, err := tensor.NewMetadata(elementType, sh)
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
	arg := Argument{Metadata: meta, Storage: backing}
	if !output {
		for i, value := range values {
			if err := writeFloat(arg, int64(i), elementType, value); err != nil {
				t.Fatal(err)
			}
		}
	}
	return arg
}

func remoteMatMulSpec() KernelSpec {
	return KernelSpec{Operation: OpMatMul, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
}

func TestRemoteBackendMatMulDifferential(t *testing.T) {
	addr, calls := startMatMulWorker(t, false)
	backend, err := NewRemoteBackend("remote-matmul", remoteMatMulClient(t, addr), NewReferenceCPUBackend())
	if err != nil {
		t.Fatal(err)
	}
	if backend.Kind() != BackendRemoteProcess || !backend.Kind().Valid() {
		t.Fatalf("remote kind = %d valid=%v", backend.Kind(), backend.Kind().Valid())
	}
	a := remoteMatrixArg(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3, false)
	b := remoteMatrixArg(t, []float64{7, 8, 9, 10, 11, 12}, 3, 2, false)
	got := remoteMatrixArg(t, make([]float64, 4), 2, 2, true)
	want := remoteMatrixArg(t, make([]float64, 4), 2, 2, true)
	spec := remoteMatMulSpec()
	if err := Run(context.Background(), backend, spec, Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{got}}); err != nil {
		t.Fatal(err)
	}
	if err := Run(context.Background(), NewReferenceCPUBackend(), spec, Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{want}}); err != nil {
		t.Fatal(err)
	}
	tol, _ := DefaultTolerance(OpMatMul, dtype.Float32)
	for i := int64(0); i < 4; i++ {
		x, err := readFloat(got, i, dtype.Float32)
		if err != nil {
			t.Fatal(err)
		}
		y, err := readFloat(want, i, dtype.Float32)
		if err != nil {
			t.Fatal(err)
		}
		if !tol.Close(x, y) {
			t.Fatalf("index %d: remote=%g reference=%g", i, x, y)
		}
	}
	if calls.Load() != 1 {
		t.Fatalf("worker handler executions = %d, want 1 (no fallback)", calls.Load())
	}
}

func TestRemoteBackendMatMulF64Differential(t *testing.T) {
	addr, calls := startMatMulWorker(t, false)
	backend, err := NewRemoteBackend("remote-matmul-f64", remoteMatMulClient(t, addr), NewReferenceCPUBackend())
	if err != nil {
		t.Fatal(err)
	}
	a := remoteMatrixArgDType(t, []float64{1.5, 2, 3, 4}, 2, 2, false, dtype.Float64)
	b := remoteMatrixArgDType(t, []float64{5, 6, 7, 8}, 2, 2, false, dtype.Float64)
	got := remoteMatrixArgDType(t, make([]float64, 4), 2, 2, true, dtype.Float64)
	want := remoteMatrixArgDType(t, make([]float64, 4), 2, 2, true, dtype.Float64)
	spec := KernelSpec{Operation: OpMatMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	if err := Run(context.Background(), backend, spec, Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{got}}); err != nil {
		t.Fatal(err)
	}
	if err := Run(context.Background(), NewReferenceCPUBackend(), spec, Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{want}}); err != nil {
		t.Fatal(err)
	}
	tol, _ := DefaultTolerance(OpMatMul, dtype.Float64)
	for i := int64(0); i < 4; i++ {
		x, err := readFloat(got, i, dtype.Float64)
		if err != nil {
			t.Fatal(err)
		}
		y, err := readFloat(want, i, dtype.Float64)
		if err != nil {
			t.Fatal(err)
		}
		if !tol.Close(x, y) {
			t.Fatalf("index %d: remote=%g reference=%g", i, x, y)
		}
	}
	if calls.Load() != 1 {
		t.Fatalf("worker handler executions = %d, want 1 (no fallback)", calls.Load())
	}
}

func TestRemoteBackendFallsBackWhenWorkerAbsent(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	deadAddr := ln.Addr().String()
	_ = ln.Close()
	backend, err := NewRemoteBackend("remote-matmul", remoteMatMulClient(t, deadAddr), NewReferenceCPUBackend())
	if err != nil {
		t.Fatal(err)
	}
	a := remoteMatrixArg(t, []float64{1, 2, 3, 4}, 2, 2, false)
	b := remoteMatrixArg(t, []float64{5, 6, 7, 8}, 2, 2, false)
	got := remoteMatrixArg(t, make([]float64, 4), 2, 2, true)
	if err := Run(context.Background(), backend, remoteMatMulSpec(), Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{got}}); err != nil {
		t.Fatalf("fallback execution failed: %v", err)
	}
	x, err := readFloat(got, 0, dtype.Float32)
	if err != nil {
		t.Fatal(err)
	}
	if x != 19 {
		t.Fatalf("fallback result[0] = %g, want 19", x)
	}
}

func TestRemoteBackendFallsBackWhenWorkerFails(t *testing.T) {
	addr, calls := startMatMulWorker(t, true)
	backend, err := NewRemoteBackend("remote-matmul", remoteMatMulClient(t, addr), NewReferenceCPUBackend())
	if err != nil {
		t.Fatal(err)
	}
	a := remoteMatrixArg(t, []float64{1, 2, 3, 4}, 2, 2, false)
	b := remoteMatrixArg(t, []float64{5, 6, 7, 8}, 2, 2, false)
	got := remoteMatrixArg(t, make([]float64, 4), 2, 2, true)
	if err := Run(context.Background(), backend, remoteMatMulSpec(), Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{got}}); err != nil {
		t.Fatalf("fallback after worker failure failed: %v", err)
	}
	if calls.Load() != 1 {
		t.Fatalf("handler executions = %d, want 1 attempt before fallback", calls.Load())
	}
	x, err := readFloat(got, 3, dtype.Float32)
	if err != nil {
		t.Fatal(err)
	}
	if x != 50 {
		t.Fatalf("fallback result[3] = %g, want 50", x)
	}
}

func TestRemoteBackendWithoutFallbackReportsError(t *testing.T) {
	addr, _ := startMatMulWorker(t, true)
	backend, err := NewRemoteBackend("remote-matmul", remoteMatMulClient(t, addr), nil)
	if err != nil {
		t.Fatal(err)
	}
	a := remoteMatrixArg(t, []float64{1, 2}, 1, 2, false)
	b := remoteMatrixArg(t, []float64{3, 4}, 2, 1, false)
	got := remoteMatrixArg(t, make([]float64, 1), 1, 1, true)
	err = Run(context.Background(), backend, remoteMatMulSpec(), Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{got}})
	if err == nil {
		t.Fatal("worker failure with no fallback must be reported")
	}
	x, err := readFloat(got, 0, dtype.Float32)
	if err != nil {
		t.Fatal(err)
	}
	if x != 0 {
		t.Fatalf("output was written despite failed remote call: %g", x)
	}
}

// TestRemoteBackendRustWorkerDifferential menjalankan worker Rust
// proses-terpisah sungguhan (biner dari cargo build --release pada
// tools/rust-adapter-worker) dan membandingkan hasilnya dengan
// referensi Pure Go. Test ini opt-in lewat GOTORCH_RUST_ADAPTER_BIN
// dan di-skip tanpanya, sehingga jalur test wajib tidak bergantung
// pada toolchain Rust.
func TestRemoteBackendRustWorkerDifferential(t *testing.T) {
	binPath := os.Getenv("GOTORCH_RUST_ADAPTER_BIN")
	if binPath == "" {
		t.Skip("GOTORCH_RUST_ADAPTER_BIN not set; build tools/rust-adapter-worker first")
	}
	addr := reserveLoopbackAddr(t)
	cmd := exec.Command(binPath, "--listen", addr)
	cmd.Env = append(os.Environ(), "GOTORCH_ADAPTER_TOKEN=bench-secret")
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_ = cmd.Process.Kill()
		_, _ = cmd.Process.Wait()
	})
	backend, err := NewRemoteBackend("remote-rust-matmul", rustWorkerClient(t, addr), NewReferenceCPUBackend())
	if err != nil {
		t.Fatal(err)
	}
	if got := backendClientIdentity(t, backend); got != "" && got != "rust-matmul-worker-1" {
		t.Fatalf("rust worker identity = %q, want rust-matmul-worker-1", got)
	}
	a := remoteMatrixArg(t, []float64{1, 2, 3, 4, 5, 6}, 2, 3, false)
	b := remoteMatrixArg(t, []float64{7, 8, 9, 10, 11, 12}, 3, 2, false)
	got := remoteMatrixArg(t, make([]float64, 4), 2, 2, true)
	want := remoteMatrixArg(t, make([]float64, 4), 2, 2, true)
	spec := remoteMatMulSpec()
	if err := Run(context.Background(), backend, spec, Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{got}}); err != nil {
		t.Fatal(err)
	}
	if err := Run(context.Background(), NewReferenceCPUBackend(), spec, Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{want}}); err != nil {
		t.Fatal(err)
	}
	tol, _ := DefaultTolerance(OpMatMul, dtype.Float32)
	for i := int64(0); i < 4; i++ {
		x, err := readFloat(got, i, dtype.Float32)
		if err != nil {
			t.Fatal(err)
		}
		y, err := readFloat(want, i, dtype.Float32)
		if err != nil {
			t.Fatal(err)
		}
		if !tol.Close(x, y) {
			t.Fatalf("index %d: rust=%g reference=%g", i, x, y)
		}
	}

	// Kasus acak yang lebih besar: Rust (ikj) dan referensi Pure Go
	// menjumlahkan dengan urutan berbeda, jadi kesetaraan exact tidak
	// dituntut — toleransi matmul terdokumentasi yang dipakai.
	const n = 96
	rng := rand.New(rand.NewSource(7))
	aVals := make([]float64, n*n)
	bVals := make([]float64, n*n)
	for i := range aVals {
		aVals[i] = rng.Float64()*2 - 1
		bVals[i] = rng.Float64()*2 - 1
	}
	aBig := remoteMatrixArg(t, aVals, n, n, false)
	bBig := remoteMatrixArg(t, bVals, n, n, false)
	gotBig := remoteMatrixArg(t, make([]float64, n*n), n, n, true)
	wantBig := remoteMatrixArg(t, make([]float64, n*n), n, n, true)
	if err := Run(context.Background(), backend, spec, Invocation{Inputs: []Argument{aBig, bBig}, Outputs: []Argument{gotBig}}); err != nil {
		t.Fatal(err)
	}
	if err := Run(context.Background(), NewReferenceCPUBackend(), spec, Invocation{Inputs: []Argument{aBig, bBig}, Outputs: []Argument{wantBig}}); err != nil {
		t.Fatal(err)
	}
	for i := int64(0); i < n*n; i++ {
		x, err := readFloat(gotBig, i, dtype.Float32)
		if err != nil {
			t.Fatal(err)
		}
		y, err := readFloat(wantBig, i, dtype.Float32)
		if err != nil {
			t.Fatal(err)
		}
		if !tol.Close(x, y) {
			t.Fatalf("random index %d: rust=%g reference=%g tolerance=%+v", i, x, y, tol)
		}
	}

	// Kasus float64: operasi wire tensor.matmul.f64 pada worker yang sama.
	specF64 := KernelSpec{Operation: OpMatMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	a64 := remoteMatrixArgDType(t, []float64{1.5, 2, 3, 4}, 2, 2, false, dtype.Float64)
	b64 := remoteMatrixArgDType(t, []float64{5, 6, 7, 8}, 2, 2, false, dtype.Float64)
	got64 := remoteMatrixArgDType(t, make([]float64, 4), 2, 2, true, dtype.Float64)
	want64 := remoteMatrixArgDType(t, make([]float64, 4), 2, 2, true, dtype.Float64)
	if err := Run(context.Background(), backend, specF64, Invocation{Inputs: []Argument{a64, b64}, Outputs: []Argument{got64}}); err != nil {
		t.Fatal(err)
	}
	if err := Run(context.Background(), NewReferenceCPUBackend(), specF64, Invocation{Inputs: []Argument{a64, b64}, Outputs: []Argument{want64}}); err != nil {
		t.Fatal(err)
	}
	tol64, _ := DefaultTolerance(OpMatMul, dtype.Float64)
	for i := int64(0); i < 4; i++ {
		x, err := readFloat(got64, i, dtype.Float64)
		if err != nil {
			t.Fatal(err)
		}
		y, err := readFloat(want64, i, dtype.Float64)
		if err != nil {
			t.Fatal(err)
		}
		if !tol64.Close(x, y) {
			t.Fatalf("f64 index %d: rust=%g reference=%g", i, x, y)
		}
	}
}

func backendClientIdentity(t *testing.T, backend *RemoteBackend) string {
	t.Helper()
	return backend.client.Identity()
}

func TestRemoteBackendSupportsOnlyDeclaredSubset(t *testing.T) {
	addr, _ := startMatMulWorker(t, false)
	backend, err := NewRemoteBackend("remote-matmul", remoteMatMulClient(t, addr), nil)
	if err != nil {
		t.Fatal(err)
	}
	a := remoteMatrixArg(t, []float64{1, 2, 3, 4}, 2, 2, false)
	b := remoteMatrixArg(t, []float64{5, 6, 7, 8}, 2, 2, false)
	got := remoteMatrixArg(t, make([]float64, 4), 2, 2, true)
	invocation := Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{got}}
	if !backend.Supports(remoteMatMulSpec(), invocation) {
		t.Fatal("declared matmul subset must be supported")
	}
	addSpec := KernelSpec{Operation: OpAdd, DType: dtype.Float32, Layout: tensor.LayoutContiguous}
	if backend.Supports(addSpec, invocation) {
		t.Fatal("non-matmul operations must not be supported by the remote subset")
	}
	f64Spec := KernelSpec{Operation: OpMatMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	if backend.Supports(f64Spec, invocation) {
		t.Fatal("float64 spec with float32 invocation must not be supported")
	}
	a64 := remoteMatrixArgDType(t, []float64{1, 2, 3, 4}, 2, 2, false, dtype.Float64)
	b64 := remoteMatrixArgDType(t, []float64{5, 6, 7, 8}, 2, 2, false, dtype.Float64)
	got64 := remoteMatrixArgDType(t, make([]float64, 4), 2, 2, true, dtype.Float64)
	if !backend.Supports(f64Spec, Invocation{Inputs: []Argument{a64, b64}, Outputs: []Argument{got64}}) {
		t.Fatal("declared float64 matmul subset must be supported")
	}
}
