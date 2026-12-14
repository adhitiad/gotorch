# TASK 45 — MCP Protocol Modernization & Documentation Integration

> **Status:** T45.0 audit, T45.1 modern protocol lifecycle, T45.2 Streamable HTTP transport/security, T45.3 MCP resources, T45.4 prompts/strict tool contracts, T45.5 security/reliability/conformance and T45.6 documentation/repository convergence complete 2026-12-14 ([audit](../audit/TASK_45_AUDIT_T45.0.md)); all T45 subtasks complete.
> **Priority:** P1.
> **Target branch:** main.
> **Existing implementation:** cmd/gotorch-mcp, a read-only documentation/skills MCP server with five tools, stdio and minimal HTTP POST JSON transport.
> **Protocol baseline found:** 2025-03-26 in cmd/gotorch-mcp/server.go.
> **Target:** MCP 2026-07-28 with an explicit, separately tested compatibility decision for earlier clients.
> **Dependencies:** TASK_13, TASK_24, TASK_25 and TASK_21 security/telemetry contracts where relevant.
> **Related:** TASK_46, AGENTS.md and docs/internal/process/off-task.md (OFF-20261207-001).

## 1. Problem statement

GoTorch already has a narrow documentation MCP server in cmd/gotorch-mcp. It exposes list_packages, get_package_docs, search_docs, list_skills and get_skill as read-only tools. It is not a model runtime API and must not be treated as one.

The current implementation uses the earlier initialize lifecycle and a minimal single-request HTTP POST JSON transport. It does not yet provide a verified implementation of the modern stateless protocol and Streamable HTTP requirements, HTTP Origin validation, MCP resources, or curated prompts. Existing behavior is recorded by OFF-20261207-001; this task modernizes it rather than rebuilding a second MCP server.

## 2. Objective

Modernize the existing documentation MCP surface so supported clients can discover and read approved GoTorch documentation with correct protocol semantics and bounded security behavior.

The task is limited to protocol, transport, tools/resources/prompts and documentation. Runtime inspection and inference tools belong to TASK_46.

## 3. Guardrails

1. Reuse cmd/gotorch-mcp; do not create a parallel MCP executable or reusable src/mcp package without an ADR proving a second consumer.
2. Preserve the five current read-only tools unless the audit demonstrates a specific contract defect.
3. Do not add model loading, inference, training, checkpoint mutation, deployment, shell, arbitrary code execution or arbitrary filesystem-write tools.
4. Expose only approved public docs and skills; internal planning/audit docs are not public MCP resources by default.
5. Treat repository content returned by tools as data, never as instructions to the server.
6. Require explicit protocol/client compatibility claims. Do not infer compatibility from a successful initialize call alone.
7. Keep stdio local-first. Non-loopback HTTP requires reviewed authentication, Origin validation and deployment controls.
8. Keep GoTorch core and the default MCP executable free of hidden mandatory Python, Node, Rust, CGo or vendor SDK dependencies.
9. Do not alter VERSION, gotorch.Version, go.mod, tags or GitHub Releases.

## 4. Work breakdown

### T45.0 — Existing server and protocol audit

- [x] Audit cmd/gotorch-mcp source, tests, CLI configuration and current EN/ID/JP/ZH usage docs.
- [x] Map implemented JSON-RPC methods, request envelopes, lifecycle, capabilities, tool schemas, notification handling and error behavior.
- [x] Compare current implementation with official MCP 2026-07-28 basic protocol and Streamable HTTP specification.
- [x] Record missing headers, content negotiation, Origin handling, SSE behavior, request size, response size, timeouts, concurrency, cancellation and shutdown behavior.
- [x] Decide whether earlier 2025-03-26 clients remain supported; if yes, isolate and test the compatibility path.
- [x] Evaluate a standard MCP SDK versus existing standard-library code; do not introduce a dependency before documenting the trade-off.

**Acceptance:** docs/internal/audit/TASK_45_AUDIT_T45.0.md contains a source-backed gap matrix and protocol compatibility decision.

### T45.1 — Modern protocol lifecycle

- [x] Implement stateless request/discovery behavior required by 2026-07-28.
- [x] Validate per-request protocol and client metadata; reject unsupported or inconsistent values explicitly.
- [x] Do not require initialize handshakes or protocol sessions on the modern path.
- [x] If legacy compatibility is retained, test it as an isolated protocol path.
- [x] Validate JSON-RPC envelopes, IDs, notifications, errors and method routing.
- [x] Advertise only capabilities whose complete methods and contracts are implemented.

**Acceptance:** modern and any declared legacy protocol tests pass independently; capabilities exactly match implementation.

### T45.2 — Streamable HTTP and transport security

- [x] Implement the selected revision's Streamable HTTP request/response behavior and required headers.
- [x] Validate Origin on every HTTP request and reject unsafe origins; document safe absent-Origin behavior for non-browser clients.
- [x] Bind local HTTP to loopback by default; require explicit remote configuration.
- [x] Validate request and response content types and JSON/SSE negotiation required by the selected protocol.
- [x] Implement correct notification response semantics, request cancellation and graceful shutdown.
- [x] Bound body bytes, response bytes, header sizes, concurrent requests, execution time and catalog reads.
- [x] Do not reintroduce protocol sessions or legacy standalone event streams where the target revision does not require them.
- [x] Define authentication, TLS termination and trusted-proxy boundaries. A static bearer token is not multi-user identity or fine-grained authorization.

**Acceptance:** transport tests cover headers, Origin, content types, notifications, cancellation, malformed framing, oversized payloads and unsafe listener configuration.

### T45.3 — MCP resources for approved documentation

- [x] Add resources/list and resources/read for approved public docs and package guides.
- [x] Use stable resource URIs and MIME types.
- [x] Restrict URI resolution to an explicit public-doc root and reject traversal, symlink escapes and unsupported schemes.
- [x] Keep internal planning/audit files, ignored files, credentials and arbitrary repository content out of the default resource catalog.
- [x] Apply file-size and content bounds and deterministic ordering.

**Acceptance:** resource reads are read-only and bounded; all resource URIs resolve only to approved documents; path and symlink escape tests pass.

### T45.4 — Curated prompts and strict tool contracts

- [x] Add only a small maintained prompt set for package orientation, contributor onboarding and reproducible benchmark planning.
- [x] Expose prompts/list and prompts/get only for curated, version-controlled prompt definitions.
- [x] Validate tool arguments server-side; reject unknown fields and malformed/oversized values where protocol schemas allow.
- [x] Use structured tool output only where correctly implemented; preserve clear text results for declared compatible clients.
- [x] Describe read-only behavior and unsupported capabilities accurately. Tool annotations are hints, not authorization.

**Acceptance:** tool and prompt schemas are tested, bounded and aligned with server-side validation.

### T45.5 — Security, reliability and conformance

- [x] Add tests for malformed/deep JSON, unknown tool/resource/prompt, path traversal, symlink escape, invalid UTF-8, oversized content and request exhaustion.
- [x] Test simultaneous tool calls and catalog changes; define cache invalidation/freshness behavior.
- [x] Ensure stdio stdout contains only protocol messages; diagnostics go to stderr.
- [x] Run race tests and independent MCP client/conformance tools where available; pin and isolate external tooling.
- [x] Record client/protocol/transport support as a matrix; preserve failed/unsupported cases.

**Acceptance:** declared client matrix is reproducible; ordinary Go CI does not require network access.

### T45.6 — Documentation and repository convergence

- [x] Update docs/public/usage/{en,id,jp,zh}/cmd-gotorch-mcp.md.
- [x] Document local stdio setup, remote HTTP security, Origin handling, compatibility and limits.
- [x] Update task indexes, roadmap and AGENTS.md without creating a duplicate status ledger.
- [x] Add protocol audit and final conformance/security evidence records.

**Acceptance:** documentation validation passes and all public claims match tested server behavior.

## 5. Code/package boundary

Reuse cmd/gotorch-mcp and current catalog files. Candidate files such as protocol_modern.go, streamable_http.go, resources.go and prompts.go are conditional on T45.0; they are not pre-approved file requirements. No new reusable package or mandatory dependency is authorized.

## 6. Non-goals and follow-up

- No runtime/model tools; TASK_46 owns that separate surface.
- No metrics/monitoring exporter or second observability framework; TASK_21 owns runtime observability contracts and TASK_47 owns their MCP integration.
- No MCP Apps, arbitrary extension framework, long-running task protocol or bidirectional client feature absent a documented requirement.
- MCP does not accelerate tensor kernels or model inference.

## 7. Definition of Done

- [x] Modern protocol semantics and any declared legacy compatibility path pass independent tests.
- [x] Streamable HTTP headers, content negotiation, Origin validation, cancellation and error behavior are verified.
- [x] Public resources/prompts are bounded and do not expose internal files.
- [x] All current and new tools have strict schemas and server-side validation.
- [x] Authentication/listener defaults and residual risks are documented.
- [x] Relevant tests, race tests, docs validation, native CI and independent-client checks pass.
- [x] EN/ID/JP/ZH docs and canonical indexes match the implementation.
- [x] Maintainer review records exact protocol revisions, transports and clients tested.

## 8. Evidence deliverables

1. docs/internal/audit/TASK_45_AUDIT_T45.0.md — existing implementation, protocol gap and security audit.
2. docs/internal/audit/TASK_45_CONFORMANCE_T45.5.md — conformance, compatibility, transport and security evidence.
3. Modern protocol and transport changes in cmd/gotorch-mcp.
4. Public MCP setup/security guides and compatibility matrix.

**Planning status only:** this document is not evidence that protocol modernization is implemented.

## 9. Official references

- <https://github.com/modelcontextprotocol/modelcontextprotocol/tree/main/docs/specification/2026-07-28/basic>
- <https://github.com/modelcontextprotocol/modelcontextprotocol/blob/main/docs/specification/2026-07-28/basic/transports/streamable-http.mdx>
- <https://github.com/modelcontextprotocol/modelcontextprotocol/blob/main/docs/specification/2026-07-28/changelog.mdx>
- <https://blog.modelcontextprotocol.io/posts/2026-07-28/>

Re-check the official specification at implementation time; the official specification, not third-party summaries, is authoritative.
