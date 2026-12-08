# `cmd/gateway` executable

> Status: `Implemented` · Path: `cmd/gateway/main.go`

## Summary

Serves the versioned HTTP inference API subset (TASK_17 T17.1) for one
local GGUF model: loads the model through the same `inference` loader as
`cmd/gguf`, wraps it with `gateway.GGUFBackend`, and serves
`/v1/chat/completions` (including SSE streaming), `/v1/models`, health,
readiness, and bounded diagnostics. Everything is pure GoTorch; no
Python, hosted service, or network dependency beyond the HTTP listener
itself. Remote-worker routing and TLS termination are not part of this
executable.

## Usage

```bash
go run ./cmd/gateway -path=model.gguf -addr=127.0.0.1:8080
curl -s localhost:8080/v1/models
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":16}'
curl -sN localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"stream":true}'
```

| Flag | Default | Purpose |
| --- | --- | --- |
| `-addr` | `127.0.0.1:8080` | Listen address (loopback by default) |
| `-path` | required | GGUF model file |
| `-model` | file base name | Registered model id |
| `-max-new` | `128` | Generator new-token cap fixed at construction |
| `-max-prompt-tokens` | `512` | Generator prompt-token cap |
| `-auth-token-env` | `GOTORCH_GATEWAY_TOKEN` | Env var holding the optional bearer token |
| `-worker` | false | Serve the worker HTTP protocol (`/worker/chat`, stream, embed) instead of the inference API |
| `-tls-cert` / `-tls-key` | empty | TLS server certificate/key files (both required together) |
| `-client-ca` | empty | CA file requiring verified client certificates (mTLS) |
| `-allow-plaintext` | false | Explicitly allow plaintext HTTP on a non-loopback address |

## Contracts

- Flag errors exit `2`; model load and serve failures exit `1`;
  graceful shutdown (SIGINT/SIGTERM) exits `0`.
- The model must carry a tokenizer bound in its GGUF metadata; there is
  no demo-tokenizer fallback on this serving path.
- The bearer token is read from the environment, never from argv, and
  is never printed. Without it, endpoints other than `/healthz` are open
  to local processes on the same machine (loopback default).
- Prompt/output content is not logged; the startup line prints only
  address, model id, auth state, scheme, and mode.
- A non-loopback `-addr` without TLS files is refused (exit 2) unless
  `-allow-plaintext` is passed; with `-client-ca`, clients must present
  certificates verifying against that CA.

## Limitations

- One embedded GGUF model only; embeddings endpoint reports the model as
  not capable until an embedding backend is registered by the embedding
  application through the `gateway` package.
- `max_tokens` per request is bounded by the gateway cap, while the
  effective generation cap is fixed by `-max-new` at construction.
- No TLS listener, worker registration, or multi-model routing in this
  executable (later TASK_17 subtasks own those).

## See also

- [`gateway` package](gateway.md)
- [`inference` package](inference.md)
- [`cmd-gguf` executable](cmd-gguf.md)
