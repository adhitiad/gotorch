# `workflow` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/workflow`

## Summary

`workflow` provides immutable typed workflow definitions, deterministic DAG
validation and ordering, and a local in-process execution engine with
per-run budgets, branching, bounded repeats, trace events, and cancellation.
Model, retrieval, and tool execution are supplied by application handlers;
the engine owns no model parsers or kernels.

## Usage

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/workflow"
)

func main() {
	def := &workflow.Definition{
		Name:    "greet",
		Version: "1",
		Nodes: []workflow.Node{
			{
				ID: "up", Kind: workflow.NodeTransform, Version: "1", OutputType: "string",
				Handler: workflow.TransformFunc(func(in workflow.NodeInput) (any, error) {
					return in.WorkflowInput.(string) + "!", nil
				}),
			},
			{
				ID: "resp", Kind: workflow.NodeResponse, Version: "1",
				DependsOn: []string{"up"}, InputType: "string", Handler: workflow.ResponseHandler,
			},
		},
	}
	run, err := workflow.NewEngine().Run(context.Background(), def, "hello", workflow.RunOptions{})
	if err != nil {
		panic(err)
	}
	fmt.Println(run.Result) // hello!
}
```

## Contracts

- `Definition.Validate` rejects duplicate node IDs, unknown kinds or
  dependencies, handler-less nodes, type mismatches between a producer's
  `OutputType` and a consumer's `InputType`, invalid `When` gating, repeats
  below 1, and dependency cycles.
- `TopologicalOrder` is deterministic: among ready nodes the lexicographically
  smallest ID runs first.
- A node with `When` runs only when its condition node (which must be listed
  in `DependsOn`) produces the expected bool; otherwise it is skipped and
  downstream inputs see `nil` for that dependency.
- `Repeat.Count` bounds per-node iteration; every iteration counts as a step
  and model calls are reserved atomically before handlers run.
- Budgets (`MaxSteps`, `MaxModelCalls`, `MaxTokens`, `MaxElapsed`,
  `MaxConcurrent`, `MaxOutputBytes`) stop the run with an error wrapping
  `errs.ErrResourceExhausted`. Model nodes may return `ModelResult` to report
  token usage.
- Handler failures are returned as `*RunError` (node ID + step) wrapping the
  cause; context cancellation yields a cancelled run status.
- `Start`/`Resume` checkpoint run state at node boundaries: completed nodes
  are never re-executed, counters are cumulative, checkpoint envelopes are
  schema-versioned and digest-verified, and tenant mismatch is rejected. The
  in-memory `CheckpointStore` keeps the newest checkpoints per tenant+run
  (configurable history) and completed runs delete their checkpoint. Node
  outputs in checkpointed runs must be JSON-serializable.

- Tools live in a `ToolRegistry` with a typed contract (name/version,
  input/output types, required capabilities and secret scopes, timeout,
  concurrency, result bound, idempotency class). A per-run `ToolPolicy`
  allowlists tools and grants capabilities/scopes/tenant; unregistered or
  unauthorized calls are rejected before the handler runs. Retries are only
  allowed for `retry_safe`/`keyed` tools, per-tool rate limits and output
  validation are enforced, and handlers run in-process — the registry is a
  policy gate, not a sandbox. `HTTPToolHandler` only speaks https to
  allowlisted hosts with bounded responses.

- Streaming and inspection: `Engine.Stream` runs a workflow in the
  background and forwards every trace event over a bounded channel
  (`RunStream`, cancellable via `RunStream.Cancel`); `Definition.Inspect`
  and `Run.Inspect` return payload-free structural summaries. Events are
  categorized (`node` start/finish/skipped/error by kind — model, retrieval,
  tool, transform — plus `budget` rejections and a `terminal` event;
  paused segments end with a `paused` event instead), and
  `TraceEvent.SafeLogLine` prints structural fields only: prompts,
  documents, tool arguments, model output, and secrets never appear in
  events, inspections, or safe log lines by default. Runnable example:
  `go run ./cmd/examples workflow`.
- Local-only and multi-tenant responsibilities: the engine is in-process
  with no network or hosted service; handlers, checkpoint stores, and
  embedders are application adapters. Tenant identity is supplied by the
  caller (`RunOptions.TenantID` / `ToolPolicy.TenantID`) and enforced by
  the engine/registry, but authentication, secret provisioning, and
  persistence choices remain the application's.

## Limitations

- This package is the graph/engine core with checkpoint/resume and the tool
  registry/policy (TASK_16 T16.1–T16.3). RAG ingestion/retrieval bindings
  (T16.4–T16.6) are not yet part of this package.
- Loops are bounded unrolled repeats per node, not graph back-edges; cyclic
  dependencies are always rejected.
- Run budgets count workflow-level resources (steps, tokens, estimated output
  bytes); they are not a substitute for `memory.Budget` byte accounting
  inside model/session execution.
- `MaxConcurrent` above 1 executes nodes level by level in parallel; trace
  sequence numbers stay deterministic per event, but `OnEvent` callback
  invocation order may differ from sequence order.

## See also

- [`inference` package](inference.md)
- [`memory` package](memory.md)
- [`storage` package](storage.md)
- [Memory model](../../guides/MEMORY_MODEL.md)
