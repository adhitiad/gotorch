# Serving API contract

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/app/serving`

## Summary

`app/serving` is an optional HTTP layer for model inference. It is deliberately
outside the tensor, kernel and model packages: it accepts an `Inferencer`
implementation and exposes a versioned JSON API under `/v1`. The package uses
only the Go standard library.

The server is a transport and lifecycle boundary, not a model loader. Loading,
tokenization and generation remain the responsibility of the injected
inferencer.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/healthz` | Liveness. Always returns `200` with `{"status":"ok"}`. |
| `GET` | `/readyz` | Readiness. Returns `200` when ready, `503` otherwise. |
| `GET` | `/v1/models` | List configured models. |
| `GET` | `/v1/model` | Metadata for the default model. |
| `GET` | `/v1/model?model_id=<id>` | Metadata for a specific model. |
| `GET` | `/v1/models/{model_id}` | Metadata for a specific model. |
| `POST` | `/v1/infer` | One inference request. |
| `POST` | `/v1/infer/stream` | Streaming inference over NDJSON. |
| `POST` | `/v1/chat/completions` | OpenAI-shaped chat subset (see Compatibility scope). |

`/healthz` and `/readyz` are public. Authentication and rate limiting apply only
to paths under `/v1/`.

## Inference request

```json
{"input": {"prompt": "hello"}}
```

The `input` field is passed to the inferencer unchanged. Unknown top-level JSON
fields, multiple JSON values and malformed bodies are rejected with `400`.
Bodies larger than `Config.MaxBodyBytes` are rejected with `413`.

Successful response:

```json
{"request_id": "req-...", "output": {"tokens": [1, 2, 3]}}
```

## Streaming response

`POST /v1/infer/stream` requires the inferencer to implement `StreamInferencer`:

```go
type StreamInferencer interface {
    InferStream(ctx context.Context, input any, emit func(any) error) error
}
```

The response uses `Content-Type: application/x-ndjson`. Each line is one event:

```json
{"request_id":"req-...","output":"token"}
{"request_id":"req-...","done":true}
```

If the inferencer returns an error after the stream has started, the server
writes a final `{"request_id":"...","error":"..."}` event. The request context is
canceled when the client disconnects or when `Config.RequestTimeout` expires;
implementations must stop when the context is done or when `emit` returns an
error.

## Chat completions

`POST /v1/chat/completions` accepts an OpenAI-shaped subset: `model`
(optional; unknown IDs are rejected with `404`), `messages` (1–128 entries
with `role` `system|user|assistant` and string `content`), `max_tokens`,
`stream`, `temperature`, `top_p`, `n` (only `1`), `stop` (string or string
array), `presence_penalty`, `frequency_penalty`, `seed` and `user`. Unknown
fields are rejected. Sampling parameters are type-validated and then
ignored: sampling is construction-time configuration of the inferencer.

The handler assembles a prompt of `role: content` lines (plus a trailing
`assistant:` line when the last message is not from the assistant) and calls
the inferencer with input `{"prompt": ..., "messages": [...], "max_tokens":
...}` (`max_tokens` omitted when unset). Assistant text is extracted from
the inferencer output: a string, `[]byte`, a map with a string `text`
field, or (fallback) the JSON encoding of the output.

Without `stream`, the response is a `chat.completion` object whose usage is
reported only when the inferencer returns `generated_tokens`
(`completion_tokens`/`total_tokens` mirror it; `prompt_tokens` is not
measured by this layer and is `0`). With `"stream": true`, the inferencer
must implement `StreamInferencer` (otherwise `501`) and the response is SSE
`chat.completion.chunk` events ending with a `finish_reason` chunk and
`data: [DONE]`. Errors on this route use the OpenAI error envelope
`{"error": {"message": ..., "type": ..., "code": ...}}` instead of the
`error`/`request_id` shape below.

## Limits

- `Config.MaxBodyBytes` bounds request bodies (default 1 MiB).
- `Config.MaxResponseBytes` bounds non-streaming responses and the cumulative
  size of a stream (default 4 MiB).
- `Config.RequestTimeout` bounds one request, including a stream (default 30s).
- `Config.RateLimit` is a hook; `RateLimiter` provides a concrete global token
  bucket with a configurable rate and burst.

A response that exceeds `MaxResponseBytes` is replaced with a `500` error. A
stream that exceeds the limit terminates with an error event when the limit
allows one to be written.

## Errors

Errors use JSON with `error` and `request_id` fields:

```json
{"error": "model not ready", "request_id": "req-..."}
```

Status codes: `400` invalid request, `401` authentication failure, `404` unknown
model, `405` wrong method, `413` oversized body, `429` rate limit, `500`
response-size or encoding failure, `501` streaming not implemented by the
inferencer, `502` inference failure, `503` not ready, `504` timeout.

## Correlation and logging

Every response carries `X-Request-ID`. A client-supplied ID is accepted only if
it is visible ASCII and at most 128 characters; otherwise the server generates
one. When `Config.Logger` is set, one structured `slog` event named
`http_request` is emitted per request with `request_id`, `method`, `path`,
`status`, `bytes` and `duration_ms`.

## SLO-like operational metrics

This section maps the signals the server actually emits to SLO-like
indicators. It defines no service-level objective and promises no
guarantee: thresholds depend on the deployment and are chosen by the
operator. The server computes no aggregates; all ratios and percentiles
below are derived by the operator from the emitted records.

Emitted signals:

- one `http_request` `slog` event per request when `Config.Logger` is set,
  with `request_id`, `method`, `path`, `status`, `bytes` and `duration_ms`;
- `X-Request-ID` on every response (for correlation with logs);
- `/healthz` (liveness, always `200`) and `/readyz` (`200` ready, `503`
  not) for probe-based availability;
- the status classes pinned by tests (see the Evidence note).

Indicator mapping:

| Indicator | Source | Notes |
| --- | --- | --- |
| Availability | `/readyz` probe result, or share of `http_request` statuses outside the server-failure class | Readiness is global for all models. |
| Error rate | Share of `5xx` statuses: `500` (response-size/encoding), `501` (streaming not implemented by the inferencer), `502` (inference failure), `503` (not ready), `504` (timeout) | `4xx` statuses (`400`, `401`, `404`, `405`, `413`, `429`) are client- or configuration-caused and are not service failures. This pairing of success and error outcomes matches `observability.SLOKindErrorRate`. |
| Latency | `duration_ms` per request | Average is direct; a p95 needs external aggregation because the server keeps no latency histogram. `Config.RequestTimeout` bounds each request (`504`). |
| Saturation / backpressure | `429` count from the global `RateLimiter` | There is no request queue in this layer, so `queue_saturation` does not apply. In-flight work is bounded only by `RequestTimeout`. |
| Payload | `bytes` per request; `413` for oversized bodies; `500` for oversized responses | Limits are `MaxBodyBytes` and `MaxResponseBytes`. |

Kinds from `observability.ReferenceSLOs` that do not map to this layer:
`queue_saturation` (no queue), `worker_availability` (no workers here),
`memory_budget` (no memory profile is exposed by the server). If an
application exports these records as metrics, `observability.EvaluateSLOs`
can evaluate definitions against the snapshots it owns; see
[Operability](OPERABILITY.md) §SLOs for the evaluation, alerting and export
contract.

Evidence note: status classes above are pinned by tests in `app/serving`
(`200`, `400`, `401`, `404`, `405`, `413`, `429`, `500`, `501`, `502`,
`503`, `504`); the target numbers are deliberately absent.

## Security notes

- The server does not terminate TLS. Deploy it behind a TLS proxy or private
  network.
- Authentication and rate limiting are hooks; the package does not ship a
  credential store or per-tenant quotas.
- The rate limiter is global, not per client, and keeps a single bucket.
- Inference errors are returned to the caller verbatim. Implementations should
  not include credentials, filesystem paths or internal stack details in error
  strings.
- Model metadata and backend diagnostics are informational. `gpu_reference`
  is a host-memory reference path and must not be reported as hardware
  acceleration.

## Compatibility scope

The core API in this document (`/v1/infer`, `/v1/infer/stream`, model
metadata) is GoTorch-specific. `/v1/chat/completions` is an OpenAI-shaped
**subset**, published exactly as described in Chat completions above: same
field names and response objects for the listed fields, but not full OpenAI
compatibility. Out of scope on every route: chat templates (messages are
joined as `role: content` lines, not rendered through a model template),
non-string message content, `tools`/`response_format`/logprobs and other
unlisted fields (rejected by strict decoding), measured `usage` beyond an
inferencer-reported `generated_tokens`, and per-model backends. The gateway
package (`src/gateway`, TASK_17) publishes the same subset shape on its own
surface; this package's route does not claim broader compatibility than the
subset above.

## Known limitations

- One inferencer serves every model in the list; `SetModels` changes metadata,
  not the execution backend.
- The model list is in memory and is not persisted.
- Readiness is global for all models.
- There is no gRPC transport, request queue, priority class or per-client rate
  limit yet.
- Streaming output ownership belongs to the inferencer: emitted values must not
  be mutated after `emit` returns.

## See also

- [`inference` package](../usage/en/inference.md)
- [Security model](SECURITY.md)
- [Known limitations](KNOWN_LIMITATIONS.md)
