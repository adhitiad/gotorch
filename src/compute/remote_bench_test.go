package compute

import (
	"context"
	"fmt"
	"math/rand"
	"net"
	"os"
	"os/exec"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/adapterproto"
	"github.com/adhitiad/gotorch/src/polyglot"
)

func benchMatrixArgs(b *testing.B, n int64) (Argument, Argument, Argument) {
	b.Helper()
	rng := rand.New(rand.NewSource(42))
	valuesA := make([]float64, n*n)
	valuesB := make([]float64, n*n)
	for i := range valuesA {
		valuesA[i] = rng.Float64()
		valuesB[i] = rng.Float64()
	}
	a := remoteMatrixArg(b, valuesA, n, n, false)
	second := remoteMatrixArg(b, valuesB, n, n, false)
	out := remoteMatrixArg(b, make([]float64, n*n), n, n, true)
	return a, second, out
}

func BenchmarkMatMulDirectReference(b *testing.B) {
	for _, n := range []int64{128, 256, 512} {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			a, second, out := benchMatrixArgs(b, n)
			backend := NewReferenceCPUBackend()
			spec := remoteMatMulSpec()
			call := Invocation{Inputs: []Argument{a, second}, Outputs: []Argument{out}}
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := Run(context.Background(), backend, spec, call); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkMatMulRemoteGoWorker(b *testing.B) {
	addr, _ := startMatMulWorker(b, false)
	backend, err := NewRemoteBackend("remote-matmul", remoteMatMulClient(b, addr), nil)
	if err != nil {
		b.Fatal(err)
	}
	for _, n := range []int64{128, 256, 512} {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			a, second, out := benchMatrixArgs(b, n)
			spec := remoteMatMulSpec()
			call := Invocation{Inputs: []Argument{a, second}, Outputs: []Argument{out}}
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := Run(context.Background(), backend, spec, call); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkMatMulRemoteRustWorker mengukur worker Rust proses-terpisah
// sungguhan. Ia hanya berjalan bila GOTORCH_RUST_ADAPTER_BIN menunjuk
// biner hasil `cargo build --release` pada tools/rust-adapter-worker;
// tanpa itu benchmark di-skip agar tidak pernah menjadi beban jalur
// test wajib.
func BenchmarkMatMulRemoteRustWorker(b *testing.B) {
	binPath := os.Getenv("GOTORCH_RUST_ADAPTER_BIN")
	if binPath == "" {
		b.Skip("GOTORCH_RUST_ADAPTER_BIN not set; build tools/rust-adapter-worker first")
	}
	addr := reserveLoopbackAddr(b)
	cmd := exec.Command(binPath, "--listen", addr)
	cmd.Env = append(os.Environ(), "GOTORCH_ADAPTER_TOKEN=bench-secret")
	if err := cmd.Start(); err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() {
		_ = cmd.Process.Kill()
		_, _ = cmd.Process.Wait()
	})
	client := rustWorkerClient(b, addr)
	backend, err := NewRemoteBackend("remote-rust-matmul", client, nil)
	if err != nil {
		b.Fatal(err)
	}
	for _, n := range []int64{128, 256, 512} {
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			a, second, out := benchMatrixArgs(b, n)
			spec := remoteMatMulSpec()
			call := Invocation{Inputs: []Argument{a, second}, Outputs: []Argument{out}}
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := Run(context.Background(), backend, spec, call); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func reserveLoopbackAddr(b testing.TB) string {
	b.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		b.Fatal(err)
	}
	addr := ln.Addr().String()
	_ = ln.Close()
	return addr
}

func rustWorkerClient(b testing.TB, addr string) *adapterproto.Client {
	b.Helper()
	client, err := adapterproto.NewClient(adapterproto.ClientOptions{
		Dial: func(ctx context.Context) (net.Conn, error) {
			var dialer net.Dialer
			return dialer.DialContext(ctx, "tcp", addr)
		},
		Credential: "bench-secret",
		Host: polyglot.HostRequirements{
			ProtocolVersions:   []int{polyglot.ProtocolVersion},
			RequiredOperations: []string{RemoteMatMulOperation, RemoteMatMulF64Operation},
			Fallback:           polyglot.FallbackPureGo,
		},
		Retry: adapterproto.RetryPolicy{MaxAttempts: 3, Backoff: 50 * time.Millisecond},
	})
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = client.Close(context.Background()) })
	// Warm handshake: worker mungkin belum listening sesaat setelah Start.
	deadline := time.Now().Add(10 * time.Second)
	for {
		if err := client.Connect(context.Background()); err == nil {
			break
		} else if time.Now().After(deadline) {
			b.Fatalf("rust worker never accepted connection: %v", err)
		}
		time.Sleep(50 * time.Millisecond)
	}
	return client
}
