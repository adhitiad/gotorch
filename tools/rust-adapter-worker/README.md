# Optional Rust compute worker (adapterproto)

A process-isolated Rust worker speaking the GoTorch `adapterproto` wire
protocol (version 1) for exactly one bounded operation subset:
`tensor.matmul.f32` and `tensor.matmul.f64` — rank-2, contiguous
row-major matrix multiplication. It exists because end-to-end measurements (below) showed
a material benefit over the Pure Go reference at larger sizes after all
serialization and transfer costs. It is optional tooling outside the Go
module: no Go build, test, or supported local inference path requires
it, and the Go `compute.RemoteBackend` falls back to the Pure Go
reference whenever this worker is absent, unreachable, incompatible, or
fails a call.

## Build

Requires a Rust toolchain (the recorded reference build used
rustc/cargo 1.100.1). The worker uses only the Rust standard library —
no crates, no FFI, no CGo:

```powershell
cargo build --release --manifest-path tools/rust-adapter-worker/Cargo.toml
```

The binary lands at
`tools/rust-adapter-worker/target/release/gotorch-rust-adapter-worker`
(`.exe` on Windows). `target/` is git-ignored; never commit binaries.

## Run

```powershell
$env:GOTORCH_ADAPTER_TOKEN = "<shared secret chosen by the operator>"
tools\rust-adapter-worker\target\release\gotorch-rust-adapter-worker.exe --listen 127.0.0.1:7411
```

Explicit setup and failure behavior:

- `--listen <addr>` is required; bind errors exit non-zero with a
  message on stderr.
- `GOTORCH_ADAPTER_TOKEN` must be set and non-empty at startup, or the
  worker exits with code 2. The token is compared against the client's
  handshake credential; mismatches get a structured `unauthorized`
  error frame and a closed connection. In production the token should
  arrive through the operator's secret management, and the transport
  must be protected by a TLS-terminating proxy or tunnel in front of
  the worker; the proxy-to-worker plain TCP leg must stay on a trusted
  local host or network. The worker itself does not terminate TLS.
- Each connection runs on its own thread and executes calls
  sequentially; at most 64 connections are served concurrently and
  additional connections are closed without a handshake. A `cancel` frame arriving mid-computation cannot
  interrupt the current call (the result is simply discarded by a
  client that already stopped waiting); cancellation takes effect
  between calls.
- Protocol resource bounds mirror the Go defaults: header ≤ 64 KiB,
  assembled payload ≤ 64 MiB, chunk ≤ 1 MiB, SHA-256 verified over the
  reassembled payload. Malformed frames, wrong chunk order, or
  inconsistent dimensions are answered with a structured error frame
  and the connection is closed; the Go side then falls back according
  to its configured fallback backend.
- Shutdown is the protocol's graceful exchange: a `shutdown` frame is
  answered with `bye` and the connection closes. Killing the process
  is always safe for correctness because the Go client treats
  transport loss as a retryable failure and the fallback reference
  produces the result.

## Go side

Applications register the backend explicitly; the default CPU registry
never selects it silently:

```go
backend, err := compute.NewRemoteBackend("rust-matmul", client, compute.NewReferenceCPUBackend())
reg.RegisterKernel(compute.KernelIdentity{
    Name: "rust-matmul", Version: 1, Backend: compute.BackendRemoteProcess,
}, backend)
```

`Supports` accepts only float32/float64 rank-2 contiguous matmul;
everything else reports unsupported so other backends (or the fallback)
handle it.

## Measured benefit (recorded 2026-12-09)

Host: Windows AMD64, AMD Ryzen 5 5600G, Go 1.27.4, rustc 1.100.1
(release, opt-level 3, LTO). Command:
`go test ./src/compute/ -run '^$' -bench MatMul(DirectReference|RemoteGoWorker|RemoteRustWorker) -benchtime=20x`
with `GOTORCH_RUST_ADAPTER_BIN` pointing at the release binary. These
are end-to-end numbers through loopback TCP, including framing, chunked
transfer, digest verification, and both kernels:

| Backend | n=128 | n=256 | n=512 |
| --- | --- | --- | --- |
| Direct Pure Go reference | 1.33 ms/op | 9.65 ms/op | 71.9 ms/op |
| Remote Go test worker | 2.11 ms/op | 15.9 ms/op | 100 ms/op |
| Remote Rust worker | 1.66 ms/op | 6.37 ms/op | 30.1 ms/op |

Repeated post-review samples (3×10 iterations) put the Rust worker at
1.42–1.62 ms/op (n=128), 8.6–9.6 ms/op (n=256), and 34–46 ms/op (n=512)
against direct Pure Go at 1.34 ms/op, 9.8–11.0 ms/op, and 73–84 ms/op
respectively — the first single-sample row above was a favourable
outlier at n=256.

Reading: at n=128 transfer and framing overhead dominates and the
remote path is not worth it; at n=256 the Rust worker is only
marginally faster end-to-end (within host noise on some samples), and
at n=512 it is consistently about 2x faster. Warm-connection numbers;
process startup plus handshake adds a one-time cost on the order of
tens of milliseconds, amortized over a long-lived client connection.
Publication rule: only delegate sizes where the measured workload
actually benefits; the Pure Go path remains correct for every size.

Differential evidence: `TestRemoteBackendRustWorkerDifferential`
(opt-in via `GOTORCH_RUST_ADAPTER_BIN`) compares Rust results against
the Pure Go reference under `compute.DefaultTolerance`, and the Rust
crate's own unit tests cover SHA-256, JSON field extraction, and the
matmul kernel.

## Licensing

The Rust source in this directory is part of this repository (MIT, see
the root `LICENSE`). It has no dependencies.
