package rag

import (
	"context"
	"testing"
)

// TestT18RAGRecallPrecision mengevaluasi recall@k, precision@k, dan ranking
// pada korpus terpin T18.0 (deterministik, Pure Go). Ini metrik kualitas
// minimum untuk P22-006/T18.4; bukan klaim kualitas model embedding produksi.
func TestT18RAGRecallPrecision(t *testing.T) {
	ctx := context.Background()
	index, err := NewExactIndex(4, MetricCosine)
	if err != nil {
		t.Fatalf("NewExactIndex: %v", err)
	}
	embedder := &t18KeywordEmbedder{}

	docs := []struct {
		id      string
		content string
	}{
		{id: "d1", content: "linear algebra matrix multiplication vectors"},
		{id: "d2", content: "matrix factorization and linear maps"},
		{id: "d3", content: "reinforcement learning cumulative reward agent"},
		{id: "d4", content: "agent actions states rewards environment"},
		{id: "d5", content: "weather forecast sunny rain tomorrow"},
	}
	for _, d := range docs {
		vecs, err := embedder.Embed(ctx, []string{d.content})
		if err != nil {
			t.Fatalf("Embed(%s): %v", d.id, err)
		}
		if err := index.Upsert(ctx, VectorRecord{ID: d.id, Vector: vecs[0], Metadata: map[string]string{"tenant_id": "t18"}}); err != nil {
			t.Fatalf("Upsert(%s): %v", d.id, err)
		}
	}

	type queryCase struct {
		name     string
		query    string
		relevant map[string]bool
		k        int
		minRec   float64
		minPrec  float64
	}
	cases := []queryCase{
		{
			name:     "algebra",
			query:    "linear algebra matrix multiplication",
			relevant: map[string]bool{"d1": true, "d2": true},
			k:        3,
			minRec:   0.50, // >=1 dari 2 relevan
			minPrec:  0.33,
		},
		{
			name:     "reinforcement",
			query:    "reinforcement learning cumulative reward",
			relevant: map[string]bool{"d3": true, "d4": true},
			k:        3,
			minRec:   0.50,
			minPrec:  0.33,
		},
	}

	for _, qc := range cases {
		t.Run(qc.name, func(t *testing.T) {
			qv, err := embedder.Embed(ctx, []string{qc.query})
			if err != nil {
				t.Fatalf("Embed query: %v", err)
			}
			hits, err := index.Search(ctx, qv[0], SearchOptions{TopK: qc.k, Filters: map[string]string{"tenant_id": "t18"}})
			if err != nil {
				t.Fatalf("Search: %v", err)
			}
			if len(hits) == 0 {
				t.Fatal("no results")
			}
			gotRelevant := 0
			for _, h := range hits {
				if qc.relevant[h.ID] {
					gotRelevant++
				}
			}
			recall := float64(gotRelevant) / float64(len(qc.relevant))
			precision := float64(gotRelevant) / float64(len(hits))
			if recall < qc.minRec {
				t.Fatalf("recall@%d = %.2f (gotRelevant=%d, relevant=%d), want >= %.2f; hits=%v", qc.k, recall, gotRelevant, len(qc.relevant), qc.minRec, hitIDs(hits))
			}
			if precision < qc.minPrec {
				t.Fatalf("precision@%d = %.2f (gotRelevant=%d, returned=%d), want >= %.2f; hits=%v", qc.k, precision, gotRelevant, len(hits), qc.minPrec, hitIDs(hits))
			}
			for i := 1; i < len(hits); i++ {
				if hits[i].Score > hits[i-1].Score {
					t.Fatalf("ranking not descending at %d: %v", i, hitIDs(hits))
				}
			}
		})
	}
}

func hitIDs(hits []SearchHit) []string {
	out := make([]string, len(hits))
	for i, h := range hits {
		out[i] = h.ID
	}
	return out
}
