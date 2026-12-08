package rag

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func mustIndex(t *testing.T, dimension int, metric Metric) *ExactIndex {
	t.Helper()
	idx, err := NewExactIndex(dimension, metric)
	if err != nil {
		t.Fatal(err)
	}
	return idx
}

func mustUpsert(t *testing.T, idx *ExactIndex, rec VectorRecord) {
	t.Helper()
	if err := idx.Upsert(context.Background(), rec); err != nil {
		t.Fatalf("Upsert %s: %v", rec.ID, err)
	}
}

func TestExactIndexCosineDeterministicOrdering(t *testing.T) {
	idx := mustIndex(t, 2, MetricCosine)
	mustUpsert(t, idx, VectorRecord{ID: "b", Vector: []float32{0, 1}})
	mustUpsert(t, idx, VectorRecord{ID: "c", Vector: []float32{1, 1}})
	mustUpsert(t, idx, VectorRecord{ID: "a", Vector: []float32{1, 0}})

	hits, err := idx.Search(context.Background(), []float32{1, 0}, SearchOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) != 3 || hits[0].ID != "a" || hits[1].ID != "c" || hits[2].ID != "b" {
		t.Fatalf("hits=%+v want a,c,b", hits)
	}
	if math.Abs(hits[1].Score-0.7071068) > 1e-6 {
		t.Fatalf("score c=%v want ~0.7071068", hits[1].Score)
	}
}

func TestExactIndexTieBreakByID(t *testing.T) {
	idx := mustIndex(t, 2, MetricCosine)
	mustUpsert(t, idx, VectorRecord{ID: "z-id", Vector: []float32{1, 0}})
	mustUpsert(t, idx, VectorRecord{ID: "a-id", Vector: []float32{1, 0}})
	hits, err := idx.Search(context.Background(), []float32{1, 0}, SearchOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if hits[0].ID != "a-id" || hits[1].ID != "z-id" {
		t.Fatalf("hits=%+v want a-id first on tie", hits)
	}
}

func TestExactIndexValidation(t *testing.T) {
	if _, err := NewExactIndex(0, MetricCosine); err == nil {
		t.Fatal("dimension 0 harus ditolak")
	}
	if _, err := NewExactIndex(2, Metric("manhattan")); err == nil {
		t.Fatal("metric tak dikenal harus ditolak")
	}
	idx := mustIndex(t, 2, MetricCosine)
	ctx := context.Background()
	bad := []VectorRecord{
		{ID: "", Vector: []float32{1, 0}},
		{ID: "dim", Vector: []float32{1, 2, 3}},
		{ID: "nan", Vector: []float32{float32(math.NaN()), 0}},
		{ID: "inf", Vector: []float32{float32(math.Inf(1)), 0}},
		{ID: "zero", Vector: []float32{0, 0}},
	}
	for _, rec := range bad {
		if err := idx.Upsert(ctx, rec); err == nil {
			t.Fatalf("Upsert %+v harus ditolak", rec.ID)
		}
	}
	if _, err := idx.Search(ctx, []float32{1, 2, 3}, SearchOptions{}); err == nil {
		t.Fatal("query dimensi salah harus ditolak")
	}
	if _, err := idx.Search(ctx, []float32{0, 0}, SearchOptions{}); err == nil {
		t.Fatal("query nol cosine harus ditolak")
	}

	dotIdx := mustIndex(t, 2, MetricDot)
	mustUpsert(t, dotIdx, VectorRecord{ID: "zero", Vector: []float32{0, 0}})
	hits, err := dotIdx.Search(ctx, []float32{0, 0}, SearchOptions{})
	if err != nil || len(hits) != 1 || hits[0].Score != 0 {
		t.Fatalf("dot zero search hits=%+v err=%v", hits, err)
	}
}

func TestExactIndexFiltersUpdateDelete(t *testing.T) {
	idx := mustIndex(t, 2, MetricCosine)
	ctx := context.Background()
	mustUpsert(t, idx, VectorRecord{ID: "a", Vector: []float32{1, 0}, Metadata: map[string]string{"tenant": "t1"}})
	mustUpsert(t, idx, VectorRecord{ID: "b", Vector: []float32{1, 0}, Metadata: map[string]string{"tenant": "t2"}})

	hits, err := idx.Search(ctx, []float32{1, 0}, SearchOptions{Filters: map[string]string{"tenant": "t1"}})
	if err != nil || len(hits) != 1 || hits[0].ID != "a" {
		t.Fatalf("filtered hits=%+v err=%v want hanya a", hits, err)
	}

	// Update: pindahkan a menjauh dari query.
	mustUpsert(t, idx, VectorRecord{ID: "a", Vector: []float32{0, 1}, Metadata: map[string]string{"tenant": "t1"}})
	hits, _ = idx.Search(ctx, []float32{1, 0}, SearchOptions{})
	if hits[0].ID != "b" {
		t.Fatalf("setelah update hits=%+v want b pertama", hits)
	}
	if err := idx.Delete(ctx, "missing"); !errors.Is(err, ErrVectorNotFound) {
		t.Fatalf("Delete missing err=%v want ErrVectorNotFound", err)
	}
	if err := idx.Delete(ctx, "b"); err != nil {
		t.Fatal(err)
	}
	if idx.Len() != 1 {
		t.Fatalf("len=%d want 1", idx.Len())
	}
}

func TestExactIndexScanBudget(t *testing.T) {
	idx := mustIndex(t, 2, MetricDot)
	for _, id := range []string{"a", "b", "c"} {
		mustUpsert(t, idx, VectorRecord{ID: id, Vector: []float32{1, 0}})
	}
	_, err := idx.Search(context.Background(), []float32{1, 0}, SearchOptions{MaxScanned: 2})
	if !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("scan budget err=%v want ErrResourceExhausted", err)
	}
}

func TestHashEmbedderDeterministic(t *testing.T) {
	embedder, err := NewHashEmbedder(4, MetricCosine)
	if err != nil {
		t.Fatal(err)
	}
	first, err := embedder.Embed(context.Background(), []string{"alpha"})
	if err != nil {
		t.Fatal(err)
	}
	second, _ := embedder.Embed(context.Background(), []string{"alpha"})
	other, _ := embedder.Embed(context.Background(), []string{"beta"})
	if len(first[0]) != 4 {
		t.Fatalf("dim=%d want 4", len(first[0]))
	}
	for i := range first[0] {
		if first[0][i] != second[0][i] {
			t.Fatal("teks sama harus menghasilkan vektor sama")
		}
	}
	same := true
	for i := range first[0] {
		if first[0][i] != other[0][i] {
			same = false
		}
	}
	if same {
		t.Fatal("teks berbeda menghasilkan vektor identik (tidak diharapkan untuk pasangan ini)")
	}
}

type reversingReranker struct{}

func (reversingReranker) Rerank(_ context.Context, _ string, hits []SearchHit) ([]SearchHit, error) {
	out := make([]SearchHit, len(hits))
	for i, hit := range hits {
		out[len(hits)-1-i] = hit
	}
	return out, nil
}

func TestRetrieverEndToEndAndRerank(t *testing.T) {
	ctx := context.Background()
	embedder, err := NewHashEmbedder(8, MetricCosine)
	if err != nil {
		t.Fatal(err)
	}
	idx := mustIndex(t, 8, MetricCosine)
	indexed, err := IndexTexts(ctx, embedder, idx, []TextRecord{
		{ID: "doc-a", Text: "cats are animals", Metadata: map[string]string{"tenant": "t1", "topic": "animals"}},
		{ID: "doc-b", Text: "stocks market prices", Metadata: map[string]string{"tenant": "t1", "topic": "finance"}},
		{ID: "doc-c", Text: "cats are animals", Metadata: map[string]string{"tenant": "t2", "topic": "animals"}},
	})
	if err != nil || indexed != 3 {
		t.Fatalf("IndexTexts indexed=%d err=%v", indexed, err)
	}

	retriever := &Retriever{Embedder: embedder, Store: idx, Reranker: reversingReranker{}}
	hits, err := retriever.Retrieve(ctx, "cats are animals", RetrieveOptions{Filters: map[string]string{"tenant": "t1"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) == 0 || hits[0].ID != "doc-a" {
		t.Fatalf("hits=%+v want doc-a pertama", hits)
	}
	reranked, err := retriever.Retrieve(ctx, "cats are animals", RetrieveOptions{Filters: map[string]string{"tenant": "t1"}, Rerank: true})
	if err != nil {
		t.Fatal(err)
	}
	if reranked[0].ID == hits[0].ID {
		t.Fatalf("rerank tidak mengubah urutan: %+v vs %+v", reranked, hits)
	}

	limited := &Retriever{Embedder: embedder, Store: idx, Budget: RetrievalBudget{MaxTopK: 1}}
	if _, err := limited.Retrieve(ctx, "cats", RetrieveOptions{TopK: 5}); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("topk budget err=%v want exhausted", err)
	}
}

func TestRetrieverIncompatibilityFailsBeforeSearch(t *testing.T) {
	ctx := context.Background()
	idx := mustIndex(t, 2, MetricCosine)
	calls := 0
	embedder := &FuncEmbedder{
		Meta: EmbeddingMetadata{Model: "m", Version: "1", Dimension: 4, Metric: MetricCosine},
		Fn: func(_ context.Context, texts []string) ([][]float32, error) {
			calls++
			out := make([][]float32, len(texts))
			for i := range out {
				out[i] = []float32{1, 0, 0, 0}
			}
			return out, nil
		},
	}
	retriever := &Retriever{Embedder: embedder, Store: idx}
	if _, err := retriever.Retrieve(ctx, "q", RetrieveOptions{}); err == nil {
		t.Fatal("dimensi embedder vs index tidak cocok harus gagal")
	}
	if calls != 0 {
		t.Fatalf("embedder jalan %d kali padahal inkompatibilitas harus gagal sebelum search/embed", calls)
	}
	if _, err := IndexTexts(ctx, embedder, idx, []TextRecord{{ID: "x", Text: "q"}}); err == nil {
		t.Fatal("IndexTexts dengan dimensi tidak cocok harus gagal")
	}
	if calls != 0 {
		t.Fatalf("embedder jalan %d kali pada IndexTexts inkompatibel", calls)
	}
}
