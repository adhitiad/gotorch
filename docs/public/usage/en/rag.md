# `rag` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/rag`

## Summary

`rag` provides the retrieval side of RAG: an embedding contract with
model/version/dimension/metric metadata, an exact Pure Go vector index
(cosine/dot) with metadata filtering and deterministic ordering, and a
`Retriever` that embeds a query, checks compatibility before searching,
and enforces explicit retrieval budgets, with optional reranking.

## Usage

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/rag"
)

func main() {
	idx, err := rag.NewExactIndex(2, rag.MetricCosine)
	if err != nil {
		panic(err)
	}
	ctx := context.Background()
	_ = idx.Upsert(ctx, rag.VectorRecord{ID: "a", Vector: []float32{1, 0}})
	_ = idx.Upsert(ctx, rag.VectorRecord{ID: "b", Vector: []float32{0, 1}})
	hits, err := idx.Search(ctx, []float32{1, 0}, rag.SearchOptions{TopK: 1})
	if err != nil {
		panic(err)
	}
	fmt.Printf("%s %.2f\n", hits[0].ID, hits[0].Score) // a 1.00
}
```

For a full pipeline, implement `rag.Embedder` (or use `rag.FuncEmbedder`),
index texts with `rag.IndexTexts`, and query with `rag.Retriever`.

## Contracts

- `EmbeddingMetadata` (model, version, dimension, metric) is validated;
  a dimension/metric mismatch against the store fails **before** search.
- `ExactIndex` rejects wrong-dimension, non-finite, and (for cosine)
  zero vectors on both upsert and query. Dot metric allows zero vectors.
- Results are deterministic: score descending, record ID ascending as the
  tie-break. `TopK` defaults to 10 when zero.
- Retrieval budgets are explicit: `MaxTopK` rejects larger requests and
  `MaxScanned` rejects candidate sets that exceed the scan budget instead
  of silently returning partial results.
- `HashEmbedder` is a deterministic test/reference embedder only; it is
  not a semantic embedding model.
- Ingestion (`Ingest`/`DocumentStore`) accepts only bounded UTF-8 plain
  text and Markdown, enforces source/chunk/count limits before any
  embedding, and produces deterministic chunks whose spans and digests
  trace back to a specific source revision. Re-ingesting identical content
  deduplicates to the same revision; deletion removes revisions and chunks
  (external vector deletion remains the caller's job).

- Composition: `Runnable` pipelines (`Pipe`/`Parallel`) and `RAGChain` (retrieve → labeled-context prompt → model → parse) with structured citations, abstention without evidence, bounded conversation memory, and text/JSON output parsers. Retrieved text is assembled as labeled untrusted data, never as instructions.

- Quality and grounding helpers: `RecallAtK`/`PrecisionAtK`/`ReciprocalRank`/`DedupHits` for retrieval fixtures, `CheckGrounding` (supported/unsupported/abstained by evidence presence, not per-claim entailment), and `RAGChain.ValidateAnswer` application validation that must pass before an answer is returned or remembered.

- Runnable document-grounded example: `go run ./cmd/examples rag` ingests a
  bounded document, indexes its chunks, and answers through `RAGChain`
  with structured citations and a grounding status — fully local, with the
  example's lexical embedder supplied through the same `Embedder` adapter
  point a production model embedder uses. `ChainEvent.SafeDescription`
  is the log-safe chain event form (stage, hit count, and error presence only). The
  engine-side `workflow` events/inspections are likewise payload-free.
- Multi-tenant responsibilities: tenant IDs and metadata filters are
  supplied by the application (`Retriever` filters / `DocumentStore`
  tenant checks); the library enforces scope on the data it is given but
  does not authenticate users or provision credentials.

## Limitations

- Only plain text and Markdown ingestion ships; other formats need their
  own parsers and security limits first. `DocumentStore` is in-memory
  reference storage — persistence is an application adapter.
- No supported TASK_14 encoder-architecture binding ships yet. Local model
  embedders and remote providers enter through `FuncEmbedder` or a custom
  `Embedder` implemented by the application.
- No approximate index or external vector database ships yet; future
  adapters implement the same `VectorStore` contract behind capability
  checks.
- Retrieval quality depends entirely on the supplied embedder.

## See also

- [`workflow` package](workflow.md)
- [`inference` package](inference.md)
- [`data` package](data.md)
