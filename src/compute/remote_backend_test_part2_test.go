package compute

import (
	"context"
	"errors"
	"math/rand"
	"os"
	"os/exec"
	"testing"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Bug hunt CP-8 (compute): tulis-hasil remote yang pendek tanpa error
// harus dilaporkan gagal, bukan sukses dengan ekor output basi.
func TestRemoteBackendShortWriteReported(t *testing.T) {
	addr, _ := startMatMulWorker(t, false)
	backend, err := NewRemoteBackend("remote-matmul", remoteMatMulClient(t, addr), nil)
	if err != nil {
		t.Fatal(err)
	}
	a := remoteMatrixArg(t, []float64{1, 2}, 1, 2, false)
	b := remoteMatrixArg(t, []float64{3, 4}, 2, 1, false)
	got := remoteMatrixArg(t, make([]float64, 1), 1, 1, true)
	got.Storage = shortWriteStorage{got.Storage}
	err = Run(context.Background(), backend, remoteMatMulSpec(), Invocation{Inputs: []Argument{a, b}, Outputs: []Argument{got}})
	if err == nil {
		t.Fatal("short write without error must be reported as failure")
	}
	if !errors.Is(err, errs.ErrInternal) {
		t.Fatalf("short write err=%v, want ErrInternal", err)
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
