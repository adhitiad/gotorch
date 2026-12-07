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

This is a GoTorch-specific API. It is **not** an OpenAI-compatible
`/v1/chat/completions` implementation. Chat templates, OpenAI request/response
schemas and compatibility tests are intentionally out of scope until generation
semantics and tokenizer behavior are stable enough to publish an exact
compatibility subset.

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
