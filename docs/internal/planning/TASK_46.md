# TASK 46 — Safe Runtime MCP Tools & Bounded Inference Access

> **Status:** Proposed — design/planning only; no runtime MCP tool is implemented by this task document.
> **Priority:** P1.
> **Target branch:** main.
> **Dependencies:** TASK_45 (modern MCP transport/security boundary), TASK_13 (security and production controls), TASK_14/TASK_15 (model runtime and memory budgets), TASK_19 (model registry/immutable revisions), TASK_21 (observability), TASK_30/TASK_32/TASK_36 (qualified inference/model paths).
> **Related:** TASK_47, .agent/rules/02-tensor-memory.md, .agent/rules/06-security-and-model-files.md, docs/public/guides/SECURITY_REVIEW.md.

## 1. Problem statement

After TASK_45 modernizes the documentation MCP server, agents may need a controlled way to inspect GoTorch runtime capabilities and invoke inference against a model already provisioned by an operator. The documentation tools must not quietly grow into a privileged runtime control plane.

The safe boundary is a small, explicitly configured, read-only runtime surface. Inference is computationally active even though it does not mutate model weights; it therefore needs admission control, resource limits, cancellation, identity, audit and an operator-controlled allowlist.

## 2. Objective

Provide MCP clients with approved runtime information and optional bounded inference without exposing arbitrary filesystem, process, shell, model-download, training, checkpoint-write, deployment or worker-control capabilities.

The MCP server must not select a model by user-provided path. The operator provisions artifacts and maps stable aliases to immutable model revisions outside MCP. A tool call can use only an enabled alias from that allowlist.

## 3. Security and architecture invariants

1. Depends on TASK_45; do not implement a second protocol stack, HTTP server or MCP lifecycle.
2. Default runtime-tools mode is disabled. The operator explicitly enables the feature and configures a finite allowlist.
3. Model selection uses opaque configured aliases and immutable revision identities, never arbitrary paths, URLs, registry queries or download instructions from the caller.
4. No shell, subprocess, dynamic code, plugin installation, filesystem writes, network egress, model download, training, fine-tuning, optimizer step, checkpoint mutation, deployment, worker control or secret management.
5. Inference may run only against a pre-provisioned, already-loaded or explicitly operator-approved model with bounded admission; no tool call may silently load an arbitrary artifact.
6. Enforce input bytes/tokens, context length, output tokens, queue depth, concurrency, wall-clock deadline, memory/workspace budget, cancellation and per-client rate/quota limits.
7. Validate authentication and authorization on every call. A tool schema, annotation or alias obscurity is not an authorization boundary.
8. Tool results and model-generated text are untrusted data. They must not be interpreted as instructions by the MCP server.
9. Logs/audit records must redact prompts, completions, secrets and filesystem details by default; TASK_21 semantics are reused.
10. Resource and failure cleanup must respect tensor ownership and close/retain contracts.
11. Runtime tools are read-only with respect to model state and repository artifacts. Inference run allocation is ephemeral and bounded.
12. Fail closed when limits, policy, model revision, backend readiness or authorization cannot be verified.

## 4. Proposed MCP tool surface

The following names are proposed contracts, not implemented tools. T46.0 must inspect existing runtime APIs and may reduce or rename the set before implementation.

| Tool | Purpose | Required boundary |
| --- | --- | --- |
| runtime_status | Report ready/degraded/unavailable state and bounded runtime summary | No secrets, raw environment, filesystem paths or unbounded inventories |
| list_approved_models | List operator-configured aliases and approved revisions | No path/URL exposure; omit disabled models |
| inspect_approved_model | Read architecture, dtype, quantization, tokenizer, revision and tested support metadata | Read-only registry/manifest lookup; distinguish tested from merely parsed |
| list_available_backends | Report backend availability and explicit reasons for unsupported/fallback states | No claim that a device exists because an adapter is registered |
| run_bounded_inference | Execute a bounded inference request against one allowlisted, pre-provisioned model | Feature disabled by default; hard input/output/time/concurrency/memory budgets; no arbitrary model load |
| get_inference_result | Retrieve the result of an inference request by opaque run ID where asynchronous execution is justified | Caller-scoped ownership; bounded retention; no cross-user result access |

Prefer synchronous bounded inference for the first implementation. Add asynchronous result retrieval only if the runtime cannot reliably meet request deadlines and a durable, cancellable run lifecycle is justified. Do not add a general job scheduler under this task.

## 5. Work breakdown

### T46.0 — Runtime/API and threat-model audit

- [ ] Trace existing model registry, model resolution, loaded-model lifecycle, inference API, context cancellation, resource budgets, backend selection and security controls.
- [ ] Identify exactly which model aliases/revisions and inference paths are qualified by existing tests. No new architecture/format is implied.
- [ ] Threat-model prompt injection, untrusted output, model alias confusion, path/URL traversal, denial of service, queue exhaustion, cross-client access, cancellation races, resource leaks and telemetry leakage.
- [ ] Decide whether inference can remain synchronous within MCP request deadlines; otherwise define a narrow run lifecycle.
- [ ] Define identity propagation and operator configuration without trusting caller-supplied identity headers.
- [ ] Record no-go conditions and residual risks before code changes.

**Acceptance:** docs/internal/audit/TASK_46_AUDIT_T46.0.md maps every proposed tool to an existing API and a tested security/resource boundary. Unsupported tools are removed from scope.

### T46.1 — Runtime MCP policy and configuration contract

- [ ] Define a default-off configuration flag and immutable model-alias allowlist.
- [ ] Validate alias syntax, uniqueness, revision identity and model status at server startup.
- [ ] Define caller identity, per-tool authorization, quotas, timeouts, concurrency and retention policies.
- [ ] Define exact interaction between MCP request cancellation and inference context cancellation.
- [ ] Expose only policy-safe configuration status; never return secrets or raw paths.

**Acceptance:** unsafe or incomplete configuration prevents runtime tools from becoming available.

### T46.2 — Read-only runtime inspection tools

- [ ] Implement only the subset of status/model/backend inspection tools approved by T46.0.
- [ ] Resolve metadata from existing model registry/runtime status contracts.
- [ ] Return capability state with explicit evidence level and fallback reason; never infer execution support from parser or adapter registration.
- [ ] Bound inventories, output bytes and per-field lengths; define stable ordering.
- [ ] Reject unknown aliases and unauthorized access without leaking whether protected aliases exist.

**Acceptance:** inspection tools are read-only, deterministic, policy-checked and covered by negative authorization/path/size tests.

### T46.3 — Bounded inference invocation (optional gated tranche)

- [ ] Implement run_bounded_inference only if T46.0–T46.2 establish a safe existing call path and an operator-configured allowlist.
- [ ] Accept a configured alias, bounded prompt/input and explicit generation parameters only; never accept paths, URLs, loader options, arbitrary backend overrides or code.
- [ ] Enforce maximum input bytes/tokens, context size, output tokens, time, concurrency, queue depth, memory/workspace budget and rate limits before and during execution.
- [ ] Propagate cancellation/deadlines; reject duplicate or expired run IDs if a run registry is used.
- [ ] Release tensors, cache leases and temporary memory on success, failure, cancellation and panic boundaries according to ownership contracts.
- [ ] Return model alias/revision, backend actually selected, generation configuration, bounded output and timing metadata. Do not report secrets or raw machine paths.
- [ ] Make model output explicit untrusted content and do not allow it to invoke tools or mutate server policy.

**Acceptance:** adversarial, cancellation, resource-exhaustion and concurrent-call tests prove hard limits and cleanup. If safe admission cannot be demonstrated, defer this tranche and ship inspection-only tools.

### T46.4 — Authentication, authorization and audit

- [ ] Reuse TASK_45 authenticated transport and propagate a verified caller principal into the tool policy layer.
- [ ] Define role/capability policy per tool; default deny.
- [ ] Enforce caller-scoped run/result access and per-principal quotas.
- [ ] Emit bounded, redacted audit events using TASK_21 contracts.
- [ ] Test token rotation/config reload behavior only if supported by selected auth boundary; otherwise require controlled restart.
- [ ] Verify no credentials, prompts, completions or local filesystem paths appear in ordinary logs/errors.

**Acceptance:** authn/authz is tested end-to-end through MCP transport; audit evidence contains metadata only and is bounded.

### T46.5 — Reliability, numerical and cross-platform qualification

- [ ] Test repeated calls, concurrent calls, context cancellation, timeouts, client disconnect, runtime shutdown, panic isolation and memory pressure.
- [ ] Verify numerical/output parity against underlying runtime path; do not compare speed until parity is established.
- [ ] Test all configured resource limits below, at and above boundary values.
- [ ] Run race and leak/lifecycle tests on concurrency-sensitive paths.
- [ ] Verify Windows AMD64, Linux AMD64 and Linux ARM64 where underlying runtime/backend supports them.
- [ ] Keep optional backend/runtime dependencies optional.

**Acceptance:** tool-level behavior preserves runtime correctness, resource budgets and platform boundaries; unsupported backends fail explicitly.

### T46.6 — Documentation and operational integration

- [ ] Document default-off enablement, alias provisioning, supported models, budgets, auth policies, output trust and incident shutdown.
- [ ] Provide generic MCP client examples without exposing sample secrets or implying universal client support.
- [ ] Update task indexes, security docs and TASK_47 handoff.
- [ ] Record exact tools, schemas, model revisions, backend/platform test matrix and limitations.

**Acceptance:** docs accurately describe deployed policy and tested runtime surface.

## 6. Package and file scope

Reuse cmd/gotorch-mcp for MCP routing and existing runtime/model registry/inference packages for execution. A small internal adapter package is allowed only if T46.0 proves it is needed to keep command wiring isolated; it must not duplicate registry, scheduler, memory manager or model loader code.

Candidate additions (conditional):

- cmd/gotorch-mcp/runtime_tools.go
- cmd/gotorch-mcp/runtime_policy.go
- focused runtime tool tests
- docs/internal/audit/TASK_46_AUDIT_T46.0.md
- docs/internal/audit/TASK_46_SECURITY_T46.4.md

No new public core API, generic agent framework, model loader, scheduler or observability subsystem is authorized by default.

## 7. Non-goals

- Remote shell, terminal, arbitrary file read/write or arbitrary HTTP fetch.
- Model discovery/download/load by user-supplied path or URL.
- Training/fine-tuning, checkpoint modification or adapter merge.
- Deployment, restart, worker enrollment/drain, cluster mutation or account administration.
- A general multi-tenant agent platform or unbounded background task queue.
- Metrics/tracing/exporter implementation; TASK_21 owns observability contracts and TASK_47 owns read-only MCP integration.
- A new MCP protocol implementation; TASK_45 owns it.

## 8. Definition of Done

- [ ] T46.0 threat model and source-to-tool mapping reviewed.
- [ ] Runtime tools are disabled by default and use only operator-configured model aliases.
- [ ] Read-only inspection tools are bounded, authenticated, authorized and deterministic.
- [ ] Bounded inference is implemented only if its optional gate is satisfied; otherwise explicitly deferred.
- [ ] No arbitrary path, URL, shell, code execution, download, training, checkpoint write or deployment tool exists.
- [ ] Hard budgets, cancellation, caller isolation, audit redaction and cleanup are verified.
- [ ] Numerical parity and relevant platform/race/security checks pass.
- [ ] Documentation and task indexes reflect the exact shipped tool surface.
- [ ] Maintainer review approves each tool independently; no implied approval of future state-changing tools.

**Planning status only:** a committed TASK_46 document does not mean MCP runtime tools exist or are enabled.
