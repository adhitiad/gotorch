// Lifecycle dan konformansi Rust worker sungguhan (T25.7): startup/
// shutdown berulang, pemulihan setelah worker mati dan token salah,
// konkurensi banyak client, penolakan terkontrol untuk konfigurasi di
// luar subset, repeated execution, dan konformansi f64 termasuk nilai
// ekstrem. Seluruh test opt-in lewat GOTORCH_RUST_ADAPTER_BIN, seperti
// TestRemoteBackendRustWorkerDifferential, agar jalur test wajib tidak
// bergantung pada toolchain Rust.
package compute

import (
	"context"
	"errors"
	"math"
	"math/rand"
	"net"
	"os"
	"os/exec"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/adapterproto"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/polyglot"
	"github.com/adhitiad/gotorch/src/tensor"
)

const rustWorkerTestToken = "bench-secret"

func requireRustWorkerBin(t *testing.T) string {
	t.Helper()
	binPath := os.Getenv("GOTORCH_RUST_ADAPTER_BIN")
	if binPath == "" {
		t.Skip("GOTORCH_RUST_ADAPTER_BIN not set; build tools/rust-adapter-worker first")
	}
	return binPath
}

func startRustWorkerProcess(t *testing.T, binPath, token string) (*exec.Cmd, string) {
	t.Helper()
	addr := reserveLoopbackAddr(t)
	cmd := exec.Command(binPath, "--listen", addr)
	cmd.Env = append(os.Environ(), "GOTORCH_ADAPTER_TOKEN="+token)
	if err := cmd.Start(); err != nil {
		t.Fatalf("start rust worker: %v", err)
	}
	t.Cleanup(func() {
		_ = cmd.Process.Kill()
		_, _ = cmd.Process.Wait()
	})
	return cmd, addr
}

func rustWorkerClientWithToken(t *testing.T, addr, credential string) *adapterproto.Client {
	t.Helper()
	client, err := adapterproto.NewClient(adapterproto.ClientOptions{
		Dial: func(ctx context.Context) (net.Conn, error) {
			var dialer net.Dialer
			return dialer.DialContext(ctx, "tcp", addr)
		},
		Credential: credential,
		Host: polyglot.HostRequirements{
			ProtocolVersions:   []int{polyglot.ProtocolVersion},
			RequiredOperations: []string{RemoteMatMulOperation, RemoteMatMulF64Operation},
			Fallback:           polyglot.FallbackPureGo,
		},
		Retry: adapterproto.RetryPolicy{MaxAttempts: 3, Backoff: 50 * time.Millisecond},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = client.Close(context.Background()) })
	return client
}

func rustF64Call(t *testing.T, backend Backend, aVals, bVals []float64, m, k, n int) []float64 {
	t.Helper()
	a := remoteMatrixArgDType(t, aVals, int64(m), int64(k), false, dtype.Float64)
	b := remoteMatrixArgDType(t, bVals, int64(k), int64(n), false, dtype.Float64)
	out := remoteMatrixArgDType(t, make([]float64, m*n), int64(m), int64(n), true, dtype.Float64)
	spec := KernelSpec{Operation: OpMatMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	if err := Run(context.Background(), backend, spec, Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{out}}); err != nil {
		t.Fatalf("Run f64 matmul %dx%dx%d: %v", m, k, n, err)
	}
	vals := make([]float64, m*n)
	for i := range vals {
		v, err := readFloat(out, int64(i), dtype.Float64)
		if err != nil {
			t.Fatal(err)
		}
		vals[i] = v
	}
	return vals
}

func referenceF64MatMul(t *testing.T, aVals, bVals []float64, m, k, n int) []float64 {
	t.Helper()
	return rustF64Call(t, NewReferenceCPUBackend(), aVals, bVals, m, k, n)
}

func assertF64Close(t *testing.T, got, want []float64) {
	t.Helper()
	tol, ok := DefaultTolerance(OpMatMul, dtype.Float64)
	if !ok {
		t.Fatal("missing f64 matmul tolerance")
	}
	if len(got) != len(want) {
		t.Fatalf("len(got)=%d len(want)=%d", len(got), len(want))
	}
	for i := range want {
		if !tol.Close(got[i], want[i]) {
			t.Fatalf("index %d: rust=%v reference=%v tol=%+v", i, got[i], want[i], tol)
		}
	}
}

func TestRustWorkerF64ExtremesConformance(t *testing.T) {
	binPath := requireRustWorkerBin(t)
	_, addr := startRustWorkerProcess(t, binPath, rustWorkerTestToken)
	backend, err := NewRemoteBackend("remote-rust-matmul", rustWorkerClient(t, addr), NewReferenceCPUBackend())
	if err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name string
		a    []float64
		b    []float64
		m    int
		k    int
		n    int
	}{
		{"negatives and near zero", []float64{-1.5, 0, 2.5, -1e-300, 3, -4}, []float64{0.5, -0.5, 1, 0, -2, 2}, 2, 3, 2},
		{"subnormal min", []float64{5e-324, 1, 2, 3}, []float64{1, 1, 1, 1}, 2, 2, 2},
		{"large magnitudes", []float64{1e150, -1e150, 1e100, 2}, []float64{1e100, 1, 1, -1e100}, 2, 2, 2},
		{"overflow to inf", []float64{1e200, 1, 1, 1}, []float64{1e200, 1, 1, 1}, 2, 2, 2},
		{"nan propagation", []float64{1, math.NaN(), 3, 4}, []float64{1, 0, 0, 1}, 2, 2, 2},
		{"inf times zero is nan", []float64{math.Inf(1), 1, 2, 3}, []float64{0, 1, 1, 0}, 2, 2, 2},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := rustF64Call(t, backend, tc.a, tc.b, tc.m, tc.k, tc.n)
			want := referenceF64MatMul(t, tc.a, tc.b, tc.m, tc.k, tc.n)
			assertF64Close(t, got, want)
		})
	}

	// Random f64 yang lebih besar: urutan akumulasi ikj Rust berbeda dari
	// referensi, dinilai terhadap toleransi f64 terdokumentasi.
	const n = 128
	rng := rand.New(rand.NewSource(11))
	aVals := make([]float64, n*n)
	bVals := make([]float64, n*n)
	for i := range aVals {
		aVals[i] = rng.Float64()*2 - 1
		bVals[i] = rng.Float64()*2 - 1
	}
	got := rustF64Call(t, backend, aVals, bVals, n, n, n)
	want := referenceF64MatMul(t, aVals, bVals, n, n, n)
	assertF64Close(t, got, want)
}

func TestRustWorkerRepeatedExecutionAndRecovery(t *testing.T) {
	binPath := requireRustWorkerBin(t)
	cmd, addr := startRustWorkerProcess(t, binPath, rustWorkerTestToken)
	client := rustWorkerClient(t, addr)
	withFallback, err := NewRemoteBackend("remote-rust-matmul", client, NewReferenceCPUBackend())
	if err != nil {
		t.Fatal(err)
	}
	noFallback, err := NewRemoteBackend("remote-rust-matmul-nofb", client, nil)
	if err != nil {
		t.Fatal(err)
	}
	a := []float64{1.5, 2, 3, 4}
	b := []float64{5, 6, 7, 8}
	want := []float64{21.5, 25, 43, 50}

	for i := 0; i < 50; i++ {
		if got := rustF64Call(t, withFallback, a, b, 2, 2, 2); !equalFloat64Slice(got, want) {
			t.Fatalf("repeated call %d = %v, want %v", i, got, want)
		}
	}

	// Worker mati di tengah jalan: host Go tidak crash; fallback
	// menghasilkan hasil yang benar, dan tanpa fallback kegagalan
	// dilaporkan tanpa menyentuh buffer output.
	if err := cmd.Process.Kill(); err != nil {
		t.Fatal(err)
	}
	if _, err := cmd.Process.Wait(); err != nil {
		t.Fatalf("wait killed worker: %v", err)
	}
	if got := rustF64Call(t, withFallback, a, b, 2, 2, 2); !equalFloat64Slice(got, want) {
		t.Fatalf("fallback after kill = %v, want %v", got, want)
	}
	{
		outArg := remoteMatrixArgDType(t, []float64{42, 42, 42, 42}, 2, 2, false, dtype.Float64)
		aArg := remoteMatrixArgDType(t, a, 2, 2, false, dtype.Float64)
		bArg := remoteMatrixArgDType(t, b, 2, 2, false, dtype.Float64)
		spec := KernelSpec{Operation: OpMatMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
		if err := Run(context.Background(), noFallback, spec, Invocation{Inputs: []Argument{aArg, bArg}, Outputs: []Argument{outArg}}); err == nil {
			t.Fatal("call to dead worker without fallback unexpectedly succeeded")
		}
		for i := 0; i < 4; i++ {
			v, err := readFloat(outArg, int64(i), dtype.Float64)
			if err != nil {
				t.Fatal(err)
			}
			if v != 42 {
				t.Fatalf("output disentuh setelah kegagalan remote: [%d]=%v", i, v)
			}
		}
	}

	// Worker direstart pada alamat yang sama: jalur remote berfungsi lagi
	// (dibuktikan dengan backend tanpa fallback).
	cmd2, addr2 := startRustWorkerProcess(t, binPath, rustWorkerTestToken)
	_ = addr2
	// Alamat yang sama dengan worker pertama dipakai ulang melalui
	// startRustWorkerProcess kedua di atas memakai alamat baru; client
	// baru menunjuk ke worker yang hidup itu.
	client2 := rustWorkerClient(t, addr2)
	restarted, err := NewRemoteBackend("remote-rust-matmul-2", client2, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := rustF64Call(t, restarted, a, b, 2, 2, 2); !equalFloat64Slice(got, want) {
		t.Fatalf("after restart = %v, want %v", got, want)
	}
	_ = cmd2
}

func TestRustWorkerWrongTokenFallsBack(t *testing.T) {
	binPath := requireRustWorkerBin(t)
	_, addr := startRustWorkerProcess(t, binPath, rustWorkerTestToken)
	a := []float64{1.5, 2, 3, 4}
	b := []float64{5, 6, 7, 8}
	want := []float64{21.5, 25, 43, 50}

	wrongClient := rustWorkerClientWithToken(t, addr, "not-the-token")
	withFallback, err := NewRemoteBackend("remote-rust-matmul", wrongClient, NewReferenceCPUBackend())
	if err != nil {
		t.Fatal(err)
	}
	if got := rustF64Call(t, withFallback, a, b, 2, 2, 2); !equalFloat64Slice(got, want) {
		t.Fatalf("wrong-token fallback = %v, want %v", got, want)
	}

	noFallback, err := NewRemoteBackend("remote-rust-matmul-nofb", wrongClient, nil)
	if err != nil {
		t.Fatal(err)
	}
	aArg := remoteMatrixArgDType(t, a, 2, 2, false, dtype.Float64)
	bArg := remoteMatrixArgDType(t, b, 2, 2, false, dtype.Float64)
	outArg := remoteMatrixArgDType(t, make([]float64, 4), 2, 2, true, dtype.Float64)
	spec := KernelSpec{Operation: OpMatMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	if err := Run(context.Background(), noFallback, spec, Invocation{Inputs: []Argument{aArg, bArg}, Outputs: []Argument{outArg}}); err == nil {
		t.Fatal("wrong-token call without fallback unexpectedly succeeded")
	}
}

func TestRustWorkerConcurrentClients(t *testing.T) {
	binPath := requireRustWorkerBin(t)
	_, addr := startRustWorkerProcess(t, binPath, rustWorkerTestToken)

	const clients = 4
	const callsEach = 20
	backends := make([]*RemoteBackend, clients)
	for i := 0; i < clients; i++ {
		client := rustWorkerClient(t, addr)
		backend, err := NewRemoteBackend("remote-rust-matmul", client, NewReferenceCPUBackend())
		if err != nil {
			t.Fatal(err)
		}
		backends[i] = backend
	}
	var wg sync.WaitGroup
	errsCh := make(chan error, clients)
	for c := 0; c < clients; c++ {
		wg.Add(1)
		go func(c int) {
			defer wg.Done()
			base := float64(c * 100)
			a := []float64{base, base + 1, base + 2, base + 3}
			b := []float64{1, 0, 0, 1}
			want := []float64{base, base + 1, base + 2, base + 3}
			for i := 0; i < callsEach; i++ {
				got := rustF64Call(t, backends[c], a, b, 2, 2, 2)
				if !equalFloat64Slice(got, want) {
					errsCh <- errors.New("concurrent client output mismatch")
					return
				}
			}
		}(c)
	}
	wg.Wait()
	close(errsCh)
	for err := range errsCh {
		t.Fatal(err)
	}
}

func TestRustWorkerBatchedRejectedControlled(t *testing.T) {
	binPath := requireRustWorkerBin(t)
	_, addr := startRustWorkerProcess(t, binPath, rustWorkerTestToken)
	backend, err := NewRemoteBackend("remote-rust-matmul", rustWorkerClient(t, addr), NewReferenceCPUBackend())
	if err != nil {
		t.Fatal(err)
	}
	aArg := floatArgDT(t, dtype.Float64, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, 2, 2, 3)
	bArg := floatArgDT(t, dtype.Float64, []float64{1, 0, 0, 1, 1, 1, 2, 0, 0, 2, 1, -1}, 2, 3, 2)
	outArg := outputArgDT(t, dtype.Float64, 2, 2, 2)
	spec := KernelSpec{Operation: OpMatMul, DType: dtype.Float64, Layout: tensor.LayoutContiguous}
	call := Invocation{Inputs: []Argument{aArg, bArg}, Outputs: []Argument{outArg}}
	if backend.Supports(spec, call) {
		t.Fatal("remote backend unexpectedly supports batched rank-3 matmul")
	}
	if err := Run(context.Background(), backend, spec, call); !errors.Is(err, errs.ErrUnsupportedBackend) {
		t.Fatalf("batched via Run: got %v, want ErrUnsupportedBackend", err)
	}
}

func TestRustWorkerRepeatedStartupShutdown(t *testing.T) {
	binPath := requireRustWorkerBin(t)
	for i := 0; i < 5; i++ {
		cmd, addr := startRustWorkerProcess(t, binPath, rustWorkerTestToken)
		client := rustWorkerClient(t, addr)
		backend, err := NewRemoteBackend("remote-rust-matmul", client, nil)
		if err != nil {
			t.Fatal(err)
		}
		got := rustF64Call(t, backend, []float64{1.5, 2, 3, 4}, []float64{5, 6, 7, 8}, 2, 2, 2)
		if !equalFloat64Slice(got, []float64{21.5, 25, 43, 50}) {
			t.Fatalf("cycle %d: got %v", i, got)
		}
		if err := client.Close(context.Background()); err != nil {
			t.Fatalf("cycle %d client Close: %v", i, err)
		}
		if err := cmd.Process.Kill(); err != nil {
			t.Fatalf("cycle %d kill: %v", i, err)
		}
		if _, err := cmd.Process.Wait(); err != nil {
			t.Fatalf("cycle %d wait: %v", i, err)
		}
	}
}

func equalFloat64Slice(a, b []float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
