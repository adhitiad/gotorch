# `gateway` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/gateway`

## Summary

`gateway` provides a versioned HTTP inference API subset for models
registered in the same process (local-only topology, TASK_17 T17.1):
`GET /healthz`, `/readyz`, `/diagnostics`, `/v1/models`,
`POST /v1/chat/completions` (with SSE streaming), and
`POST /v1/embeddings`, using only the Go standard library HTTP server.
Endpoint names follow the OpenAI subset shapes; that does not imply full
OpenAI API compatibility. Worker registration, routing, client/worker
authentication with scopes and tenant quotas, TLS/mTLS helpers, and audit
events are covered below; multi-host operation remains opt-in evidence
(see the runbook), not a shipped claim.

## Usage

```go
package main

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"

	"github.com/adhitiad/gotorch/src/gateway"
)

func main() {
	backend := gateway.FuncChatBackend{
		GenerateFn: func(_ context.Context, _ string, _ int) (string, gateway.Usage, error) {
			return "hello from gateway", gateway.Usage{PromptTokens: 2, CompletionTokens: 3}, nil
		},
	}
	srv, err := gateway.NewServer([]gateway.Model{{ID: "demo", Chat: backend}}, gateway.Config{})
	if err != nil {
		panic(err)
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()
	resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"model":"demo","messages":[{"role":"user","content":"hi"}],"max_tokens":8}`))
	if err != nil {
		panic(err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	fmt.Println(resp.StatusCode, strings.Contains(string(body), "hello from gateway")) // 200 true
}
```

For a real local model, run `go run ./cmd/gateway -path=model.gguf` (see
the `cmd-gateway` page), or adapt `inference.TextGenerator` /
`inference.GGUFGenerator` / `rag.Embedder` through the shipped backend
adapters.

## Contracts

- Chat and embeddings are distinct capabilities in model metadata;
  requesting an operation a model does not support fails before any
  backend call.
- Prompt assembly is deterministic: `role: content` lines joined by
  newline, ending with an `assistant:` cue unless the last message is
  from the assistant. Only system/user/assistant string messages are in
  the subset; tool/function content is rejected.
- Sampling parameters (`temperature`, `top_p`, penalties, `seed`,
  `stop`, `user`) are type-validated and then ignored: sampling is
  construction-time backend configuration. `n` other than 1 and unknown
  JSON fields are rejected.
- Limits are explicit and bounded: request body bytes, message count,
  assembled prompt bytes, `max_tokens` cap and default, embedding input
  count/bytes, generated response bytes, and optional per-request
  duration. Backend token limits still apply inside the backend.
- Every response carries `X-Request-Id` (client-supplied when valid,
  otherwise server-generated). Errors use one structured JSON shape with
  static generic messages: prompts, backend error text, and secrets are
  never echoed.
- Streaming uses Server-Sent Events: one chunk per backend delta, a
  final chunk with `finish_reason`, then `data: [DONE]`. A backend
  failure after streaming starts is sent as an `error` event without
  `[DONE]`; client disconnect cancels the backend context. One HTTP
  request is exactly one generation: no automatic retry.
- If `Config.AuthToken` is set, all endpoints except `/healthz` require
  `Authorization: Bearer <token>` (constant-time comparison). This is a
  transitional single-token gate, not the scoped auth of later work.
- GGUF adapter note: per-request `max_tokens` cannot be forwarded into
  `inference.GGUFGenerator`, whose generation cap is fixed at
  construction; the generator cap is effective and is never exceeded.

- Worker directory (`Directory`): workers register a versioned
  `CapabilityDescriptor` (model revision, architecture, tokenizer,
  quantization, operators, context limit, platform, memory bytes,
  max concurrency, tasks). Registration requires successful worker
  authentication (when an authenticator is configured) and a mandatory
  application `Verifier` approval; rejected descriptors are never
  stored. A heartbeat lease (default 15s) keeps registrations fresh;
  expired leases are rejected and swept. Model readiness is a separate
  gate from process liveness: registrations start in `loading`, and
  only `MarkReady` (which re-runs the verifier) makes a worker eligible.
  `Directory.Eligible` returns only ready, lease-fresh descriptors
  matching the query (model, task, context, memory, platform, required
  operators), deterministically ordered; request routing over workers
  is a later subtask.

- Routing and scheduling (`Router`, optional via `Config.Router` or
  `Server.SetRouter`): policies `local_first` (default), `local_only`,
  `workers_only`, and `least_loaded`. Dispatch matches model/task
  through the worker directory plus local backends, honoring
  quantization, platform, context, required operators, and memory fit,
  then chooses the least loaded candidate. Jobs waiting for a slot sit
  in a bounded fair queue (per-key round-robin, total and per-key caps;
  overflow is rejected immediately and surfaces as 429) and honor
  context deadlines while queued. Reservations count concurrency slots
  and estimated bytes per worker. Retry/failover: embeddings are
  retryable; chat generation retries only with an `Idempotency-Key` and
  never after the first streamed delta. Duplicate non-stream keys join
  the single in-flight execution or return its cached result (bounded
  retention); stream keys are single-use and reuse is rejected (409).
  `Router.Stop` cancels queued work and bounds in-flight completion by
  its context. `EmbedBatcher` coalesces concurrent single-input embeds
  per backend (size- or window-triggered flush). Generation batching
  and prefill/decode scheduling are not claimed: backend contracts do
  not expose that separation yet.

- Streaming relay and session affinity: worker deltas pass through a
  bounded pipe (items and bytes configurable; defaults 16 and 256 KiB)
  to the SSE writer, so a slow client blocks the producer with
  backpressure instead of unbounded buffering. Client disconnect,
  deadline, or writer error cancels the pipe and the executor context
  and releases the worker slot and reservation. `X-Session-Id` (HTTP) /
  `RouteRequest.SessionID` gives routing affinity to the last
  successful worker while it remains eligible; the executor receives
  the session id for worker-side session/KV state (local stateless
  backends ignore it). Worker loss never migrates KV state: the session
  re-routes and starts from the request transcript. Restarting a stream
  after its first delta happens only with explicit permission
  (`X-Gateway-Allow-Restart: true` / `AllowStreamRestart`).

## Security

- Client authentication is scope-based: `StaticClientAuthenticator`
  verifies hashed API keys (constant-time), supports key rotation
  overlap windows and expiry, and binds each key to a tenant and scopes
  (`models:read`, `chat:create`, `embeddings:create`,
  `diagnostics:read`). Endpoints enforce their scope; lack of scope is
  403. The legacy single `AuthToken` remains as a local-dev shortcut
  with all scopes. `/healthz` is always unauthenticated.
- Worker authentication: the directory authenticates every
  registration, heartbeat, readiness, drain, and deregister action when
  an authenticator is configured, and the authenticated identity must
  match the descriptor worker ID (`StaticTokenAuthenticator` for local
  loops, `DistributedPeerAuthenticator` over the existing distributed
  authenticator, or an application mTLS authenticator). Capability
  verification stays mandatory and separate from authentication.
- Tenant isolation: per-tenant quotas (token-bucket rate plus max
  concurrent) return 429 with `Retry-After`; `TenantModels` restricts
  which models a tenant can list or call (denied models are hidden from
  `/v1/models` and `/v1/models/{id}`). Authenticated tenant identity
  also becomes the router queue key, so one tenant cannot starve the
  fair queue of others. Retrieval/workflow tenant isolation itself
  lives in `rag` filters and workflow checkpoint stores (tenant-keyed
  there) and is not reimplemented here.
- Audit events (`AuditSink`) carry only time, request ID, tenant/key or
  worker ID, action, model, and outcome. The event type has no payload
  fields, so prompts, documents, tokens, outputs, and secrets cannot be
  recorded through it.
- TLS: `ServerTLSConfig`/`ClientTLSConfig` build TLS 1.2+ configs;
  providing a client CA requires verified client certificates (mTLS).
  `cmd/gateway` refuses plaintext HTTP on non-loopback addresses unless
  `-allow-plaintext` is passed explicitly.

Threat model (summary): clients are untrusted — all bodies are bounded
and schema-validated, model IDs outside the ID charset are rejected,
and error messages are static. Workers are untrusted until
authenticated; a worker that dies mid-request surfaces as a bounded
upstream error with failover only under the retry rules, never partial
silent success. Prompt injection is a model-layer concern: the gateway
labels retrieved/tool text as untrusted data in the `rag`/`workflow`
layers and never logs prompt content. The gateway itself dials no
outbound connections; application executors that call out must
allowlist destinations (see the workflow HTTP tool policy).

## Operations runbook

- Startup: build one `Server` (plus optional `Router`); for local models
  register static models, for workers register descriptors and call
  `MarkReady` only after the worker proves load (see Directory). Check
  `/readyz` (200 only when at least one model is registered) and
  `/diagnostics` before serving traffic.
- Metrics: `/diagnostics` exposes request counters, limits, worker
  states/lease expiry, and — with a router — per-worker aggregates:
  active/peak concurrency, reserved vs declared memory bytes,
  completed/failed, tokens and tokens/sec, average execution, first
  token (TTFT), and queue-wait times, plus local/worker/affinity pick
  counts. Latency percentiles are not retained; averages only.
- Graceful shutdown: stop accepting traffic at the load balancer, call
  `Server.Shutdown` (HTTP drain, then `Router.Stop` cancels queued work
  and bounds in-flight jobs by the shutdown context). Workers drain via
  `Directory.BeginDrain`: no new dispatch, running jobs finish.
- Worker loss: kill/restart is detected by lease expiry (default 15s).
  In-flight jobs on the lost worker fail as upstream errors and fail
  over only under the retry rules above; `SweepExpired` reclaims stale
  registrations. A replacement worker re-registers, re-verifies, marks
  ready, and rejoins eligibility automatically.
- Queue saturation: watch `router.pending`; sustained saturation means
  raise worker concurrency/capacity or `MaxQueue` deliberately — new
  overload is bounded 429, never unbounded growth.
- Multi-host (opt-in, not claimed from loopback tests): run
  `go run ./cmd/gateway -worker -path=model.gguf` on the worker host
  (with TLS/mTLS flags), point a gateway `HTTPWorkerExecutor` at it,
  register its descriptor with the worker host platform, and run
  `TestMultihostWorkerOptIn` with `GOTORCH_GATEWAY_WORKER_URL` set
  (the `.github/scripts/gateway-multihost-verify.ps1`/`.sh` wrappers run
  exactly that harness). Multi-process loopback evidence exists,
  including mTLS across OS processes, and cross-OS evidence now also
  exists between a Windows host worker process and a router running
  in a WSL2 guest (chat, stream, and embeddings passed; killing the
  host worker made the guest harness fail with connection refused,
  and a restarted worker recovered it). A WSL2 guest is a separate
  OS/kernel environment on the same physical machine over the
  mirrored loopback network, so that is stronger than single-OS
  loopback but is still not evidence for separate physical machines,
  which remains unverified and must not be claimed from these results.

## Limitations

- The router dispatches to registered workers through application
  `WorkerExecutor` adapters; this package ships no worker wire protocol
  or multi-process transport (later subtasks own those), and the local
  fast path through static models remains available without any worker.
- No TLS termination is configured by `ListenAndServe`; terminate TLS in
  the embedding application or keep the default loopback bind.
- Usage token counts are exactly what the backend reports; backends that
  do not report prompt tokens yield 0 (meaning not reported) there.
- Tenant isolation, per-client quotas, and TLS/mTLS worker auth are
  later gateway subtasks; the single optional bearer token is not a
  substitute.

## See also

- [`inference` package](inference.md)
- [`rag` package](rag.md)
- [`cmd-gateway` executable](cmd-gateway.md)
