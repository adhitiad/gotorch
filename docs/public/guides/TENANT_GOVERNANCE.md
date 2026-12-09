# Tenant Isolation and Resource Governance

GoTorch enforces tenant isolation at resource boundaries, not only at HTTP handlers. A tenant identity is always derived from an authenticated principal; a tenant ID supplied in a request body, an unauthenticated header, document content, or model output never establishes identity or permissions.

## Identity and authorization

- Principals (`human`, API-key `client`, `service`, and in-process `local`) are carried through `context.Context` and re-checked at the resource owner.
- Authorization is deny by default. Policy rules are typed by action and resource kind, support role and attribute matching, and never match across tenants unless a rule explicitly allows cross-tenant access.
- Delegated local execution without a principal remains the trusted in-process mode. Enforcement becomes fail-closed as soon as an authenticated principal is present.

## Enforcement matrix

| Boundary | Tenant scope source | Enforcement |
| --- | --- | --- |
| Model registry lookup, resolve, list, publish | Authenticated principal vs entry owner | Owner entries are visible only to their tenant; publish stamps the publisher tenant; persisted removal on offboarding |
| Document store reads and deletes | Principal tenant vs document tenant | Cross-tenant reads and deletes are rejected; empty tenant arguments are rejected once a principal is present |
| Vector retrieval | Principal tenant filter | Tenant filter is injected from the principal, conflicting filters are rejected, and hits stamped with another tenant are dropped after search |
| Workflow resume, checkpoints, tools | Principal tenant vs run/checkpoint/policy tenant | Resume tenant derives from the principal; checkpoint access is tenant-checked; tool rate limits and idempotency are partitioned per tenant |
| Prefix and KV cache reuse | Semantic cache key tenant | Reuse keys must prove a tenant; partial keys never fall back to the shared legacy bucket |
| Inference scheduling admission and results | Authenticated principal tenant (declared `RequestMeta.Tenant` must match) and principal quotas | Idempotency and completed results are namespaced by the principal tenant even when request metadata omits it; optional quota budgets are reserved at acceptance and released at completion or queue drain |
| Gateway routing | Authenticated client identity | Session affinity, idempotency, fair-queue keys, and embed batching are partitioned per tenant; the HTTP tenant limiter enforces request rate and concurrency at the edge |

## Resource budgets

Per-tenant budgets cover requests, concurrency, tokens, queue items, memory bytes, mapped bytes, KV-cache bytes, documents, and tool calls. Limits combine three mechanisms, all of which must pass:

- In-flight gauges return capacity on release or lease expiry.
- Fixed windows cap consumption per window; release does not refund window consumption, so retries cannot replay the same allowance.
- Token buckets refill continuously with a configurable burst.

Reservations are atomic across dimensions: if one dimension exceeds its limit, no dimension is charged. Idempotency keys make retries charge once. Operator overrides require an explicit quota-override authorization and are still recorded.

## Usage accounting

Usage events are schema-versioned and carry a provenance label on every value: `measured` (for example tokenizer counts and wall-clock model time), `estimated` (for example pre-request cost estimates), or `derived` (for example totals computed from an inventory). Aggregates never merge provenance classes. Delivery is idempotent per tenant and event ID, and exporters are application-owned interfaces with no billing vendor involved.

## Credentials

Scoped credentials cover client API keys, service/worker tokens, and tool secrets. Only hashes are stored; comparison is constant-time; rotation keeps the previous secret valid for a bounded overlap; revoked, expired, and not-yet-valid credentials are rejected. Issued secrets are redacted in text and JSON forms and never appear in errors, audit records, metering events, or workflow checkpoints.

## Audit records

Authorization decisions, quota rejections, artifact access, authentication failures, and administrative actions can be recorded in a bounded hash-chained audit store. Verification detects altered content, deleted middle records, and reordering within the retained set. Export is a JSON Lines snapshot; operators should anchor the exported head hash externally to detect tail truncation and export before bounded retention evicts records. Decision diagnostics expose only the policy version, reason code, and rule index.

## Tenant offboarding

Offboard in this order: export audit and metering evidence first, revoke the tenant credentials, invalidate cached decisions, remove registry entries and stored documents/checkpoints, verify that tenant-scoped lookups now fail, and only then forget quota and metering state if the retention decision requires erasing accounting traces. Keep the last audit head anchor outside the store as evidence that removal was deliberate.

## Limitations

- In-process library calls without a principal run in trusted local mode and keep legacy behavior; remote deployments must authenticate at the gateway or worker boundary.
- Content-addressed artifact blobs are opened by digest through the trusted local store API; tenant checks live at registry lookup, not at digest resolution.
- Direct vector-store calls are an internal trusted API; tenant enforcement lives in the document store and retriever above it.
- Gateway HTTP requests are limited by the gateway tenant limiter; unifying that limiter onto the shared quota manager is follow-up work.
- Usage-event producers at gateway, inference, and quota boundaries follow the same contracts but are wired incrementally; metering, quota, and audit state are in-memory per process unless the application provides shared backends through the documented interfaces.
