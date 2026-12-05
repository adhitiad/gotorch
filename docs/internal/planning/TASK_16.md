# TASK 16 — Agent Workflow & Retrieval-Augmented Generation Engine

> **Status:** Planned  
> **Target branch:** main  
> **Target implementation phase:** P20  
> **Dependencies:** TASK_6 model/tokenizer workflows; TASK_8 data contracts; TASK_9 inference sessions; TASK_10 extension policy; TASK_13 security; TASK_14 model runtime; TASK_15 memory/residency.

## 1. Objective

Build a Go-native orchestration engine for bounded agent workflows and Retrieval-Augmented Generation (RAG). Applications must be able to compose model calls, retrieval, tools, validation, branching and durable state using explicit Go contracts rather than unbounded prompt loops or provider-specific orchestration.

## 2. Product boundaries

- The engine is a reusable library under src/; application-specific business rules and external integrations stay under app/.
- Model execution goes through TASK_14 ModelRuntime/ModelSession interfaces. Agent orchestration must not own model-format parsers or CPU kernels.
- RAG retrieval is a data-access system: document permissions, tenant scope, source revision and provenance are checked independently of model prompts.
- Tool output and retrieved documents are untrusted data. They must never be treated as system instructions.
- The initial exact in-memory vector index is a correctness/reference implementation. Approximate indexes and external vector databases are optional adapters with separately tested behavior.
- No arbitrary code execution, shell access, unrestricted filesystem access or unrestricted network access is enabled by default.

## 3. Work breakdown

### T16.0 — Agent and RAG requirements audit

- [ ] Inventory existing extension, data, tokenizer, embedding, model runtime, distributed task and checkpoint contracts.
- [ ] Define initial use cases: single-agent workflow, retrieval-backed answer, tool-assisted workflow and resumable multi-step run.
- [ ] Define the trust model for prompts, retrieved documents, tool results, secrets, tenant identity and execution state.
- [ ] Set explicit scope for supported ingestion types and vector-store adapters.

**Acceptance:** each use case has a data-flow diagram, threat boundary and test fixture.

### T16.1 — Typed workflow graph and execution engine

- [ ] Define immutable workflow definitions with typed inputs/outputs and versioned node descriptors.
- [ ] Implement deterministic DAG validation, dependency ordering, branching, bounded loops and cycle detection.
- [ ] Define node types for model inference, retrieval, tool invocation, transform, condition, validation and response assembly.
- [ ] Add execution context, run IDs, step IDs, trace events, cancellation and structured errors.
- [ ] Enforce per-run budgets for total steps, model calls, tokens, elapsed time, concurrent tasks and output bytes.
- [ ] Keep a local in-process fast path; a basic workflow must not require a server or network.

**Acceptance:** a workflow is deterministic under a fixed model/tool result set and cannot exceed configured step or resource budgets.

### T16.2 — Agent state, memory and resumability

- [ ] Define run state separately from prompt history, retrieved context and long-term application memory.
- [ ] Add typed state transitions and checkpoint schema/versioning.
- [ ] Support pause, resume, cancellation and terminal states without duplicating completed side effects.
- [ ] Require idempotency keys for retryable side-effecting tool operations.
- [ ] Define retention, redaction and deletion rules for conversations, tool arguments and execution traces.
- [ ] Enforce per-tenant state isolation when an application supplies tenant identity.

**Acceptance:** interrupted workflows resume from a validated checkpoint without silently repeating a committed side effect.

### T16.3 — Tool registry and policy enforcement

- [ ] Define a tool contract with name/version, typed input/output schema, required capabilities, timeout, concurrency limit and idempotency classification.
- [ ] Implement registry validation and per-run tool allowlists.
- [ ] Add policy checks before invocation and after output; enforce tenant, resource and secret scopes.
- [ ] Add per-tool rate limits, retries only for declared retry-safe tools, bounded result size and cancellation.
- [ ] Provide safe adapters for Go functions and explicitly approved HTTP integrations.
- [ ] Keep executable extensions outside the default trusted boundary; do not claim sandboxing without an actual sandbox.

**Acceptance:** a workflow cannot invoke an unregistered or unauthorized tool, and tool failures cannot bypass run budgets.

### T16.4 — RAG ingestion and document lifecycle

- [ ] Define source, document, revision, chunk and provenance contracts with stable IDs and content digests.
- [ ] Start with bounded plain-text and Markdown ingestion; add other document formats only with separate parsers and security limits.
- [ ] Implement deterministic chunking with overlap, metadata retention and traceable source spans.
- [ ] Add deduplication, revision handling, deletion and re-index workflows.
- [ ] Enforce file-size, encoding, page/record, chunk-count and content-length limits before embedding.

**Acceptance:** every retrieved chunk can be traced to a specific source revision and source span.

### T16.5 — Embedding, vector storage and retrieval

- [ ] Define an embedding interface with model/version/dimension metadata and context cancellation.
- [ ] Use TASK_14 models for local embeddings where a supported embedding architecture exists; permit optional remote-provider adapters without making them core dependencies.
- [ ] Define a vector-store contract for insert, update, delete, metadata filter, exact search and deterministic result ordering.
- [ ] Implement an exact Pure Go cosine/dot-product reference index with dimension, zero-vector and non-finite-value validation.
- [ ] Add optional approximate-index or external-store adapters only behind capability contracts.
- [ ] Implement top-k retrieval, metadata filtering, optional reranking and explicit retrieval budgets.

**Acceptance:** the same corpus/query produces deterministic exact-index results and embedding incompatibilities fail before search.

### T16.6 — Grounded answer assembly and evaluation

- [ ] Preserve chunk IDs, source revisions and character/page spans through prompt assembly.
- [ ] Emit structured citations/provenance alongside generated text; never fabricate a source citation when retrieval returned none.
- [ ] Add prompt-injection resistance tests using malicious instructions embedded in retrieved documents and tool output.
- [ ] Add retrieval quality fixtures for recall@k, precision@k, ranking and duplicate suppression.
- [ ] Add answer-grounding checks that distinguish supported statements, unsupported statements and abstentions.
- [ ] Keep model output untrusted until application validation succeeds.

**Acceptance:** a RAG response can be audited back to retrieved source spans, and evaluation detects missing or irrelevant evidence.

### T16.7 — APIs, examples and observability

- [ ] Expose library APIs for workflow definition, validation, run, stream, inspect, pause, resume and cancel.
- [ ] Provide runnable Go examples for a tool workflow and a document-grounded RAG workflow.
- [ ] Emit safe structured events for node start/finish, model call, retrieval, tool call, budget rejection and terminal state.
- [ ] Redact prompts, documents, tool arguments, tokens and secrets from default logs.
- [ ] Document local-only use, optional adapters and multi-tenant application responsibilities.

**Acceptance:** fresh Go applications can run the examples without Python services or a mandatory hosted orchestration platform.

## 4. Dependencies and downstream mapping

P20 maps to TASK_16. It consumes TASK_14 model runtime and TASK_15 storage/memory contracts, and it provides workflow/RAG APIs to TASK_17. TASK_16 is not a distributed gateway; the local workflow engine must remain useful on one machine.

## 5. Definition of Done

- [ ] Typed, bounded and resumable agent workflows work locally.
- [ ] Tools are registered, permission-scoped, timeout-bounded and auditable.
- [ ] The RAG pipeline supports versioned sources, chunking, embeddings, exact retrieval and provenance.
- [ ] Tenant/source authorization is applied before content is exposed to model context.
- [ ] Prompt-injection, malformed-input, resource-limit and cancellation tests pass.
- [ ] Examples and evaluation fixtures are reproducible.

**Guardrail:** an agent is a bounded workflow over explicit model and tool capabilities, not an autonomous loop with unrestricted authority.
