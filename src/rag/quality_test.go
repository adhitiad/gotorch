package rag

import (
	"context"
	"testing"
)

func TestRetrievalMetrics(t *testing.T) {
	relevant := map[string]bool{"a": true, "c": true}
	ranked := []string{"x", "a", "c", "b"}
	if got := RecallAtK(ranked, relevant, 2); got != 0.5 {
		t.Fatalf("recall@2=%v want 0.5", got)
	}
	if got := RecallAtK(ranked, relevant, 4); got != 1 {
		t.Fatalf("recall@4=%v want 1", got)
	}
	if got := PrecisionAtK(ranked, relevant, 2); got != 0.5 {
		t.Fatalf("precision@2=%v want 0.5", got)
	}
	if got := PrecisionAtK(ranked, relevant, 4); got != 0.5 {
		t.Fatalf("precision@4=%v want 0.5", got)
	}
	if got := ReciprocalRank(ranked, relevant); got != 0.5 {
		t.Fatalf("rr=%v want 0.5 (relevant pertama di peringkat 2)", got)
	}
	if got := ReciprocalRank(ranked, map[string]bool{"zzz": true}); got != 0 {
		t.Fatalf("rr tanpa relevan=%v want 0", got)
	}
}

func TestDedupHits(t *testing.T) {
	hits := []SearchHit{{ID: "a", Score: 3}, {ID: "b", Score: 2}, {ID: "a", Score: 1}}
	out := DedupHits(hits)
	if len(out) != 2 || out[0].ID != "a" || out[0].Score != 3 || out[1].ID != "b" {
		t.Fatalf("dedup=%+v", out)
	}
}

func TestCheckGroundingStatuses(t *testing.T) {
	supported := CheckGrounding(Answer{Text: "Cats are mammals. They sleep a lot.", Citations: []Citation{{ChunkID: "c1"}}})
	if supported.Status != GroundingSupported || supported.Claims != 2 || !supported.Supported() {
		t.Fatalf("supported=%+v", supported)
	}
	unsupported := CheckGrounding(Answer{Text: "The moon is made of cheese."})
	if unsupported.Status != GroundingUnsupported || unsupported.Claims != 1 {
		t.Fatalf("unsupported=%+v", unsupported)
	}
	abstained := CheckGrounding(Answer{Abstained: true})
	if abstained.Status != GroundingAbstained {
		t.Fatalf("abstained=%+v", abstained)
	}
	empty := CheckGrounding(Answer{})
	if empty.Status != GroundingAbstained {
		t.Fatalf("empty=%+v want abstained", empty)
	}
}

// TestRetrievalQualityFixture adalah fixture kualitas deterministik:
// query yang sama persis dengan teks dokumen relevan harus menempatkan
// dokumen itu di peringkat pertama (cosine vektor identik = 1).
func TestRetrievalQualityFixture(t *testing.T) {
	ctx := context.Background()
	embedder, err := NewHashEmbedder(8, MetricCosine)
	if err != nil {
		t.Fatal(err)
	}
	idx, err := NewExactIndex(8, MetricCosine)
	if err != nil {
		t.Fatal(err)
	}
	docs := []TextRecord{
		{ID: "d1", Text: "cats are small domesticated mammals", Metadata: map[string]string{"tenant_id": "t1"}},
		{ID: "d2", Text: "stocks trade on public exchanges daily", Metadata: map[string]string{"tenant_id": "t1"}},
		{ID: "d3", Text: "volcanoes erupt with molten lava flows", Metadata: map[string]string{"tenant_id": "t1"}},
	}
	if _, err := IndexTexts(ctx, embedder, idx, docs); err != nil {
		t.Fatal(err)
	}
	retriever := &Retriever{Embedder: embedder, Store: idx}
	queries := []struct {
		query     string
		relevant  map[string]bool
		wantFirst string
	}{
		{"cats are small domesticated mammals", map[string]bool{"d1": true}, "d1"},
		{"stocks trade on public exchanges daily", map[string]bool{"d2": true}, "d2"},
	}
	var recallSum, precisionSum, rrSum float64
	for _, q := range queries {
		hits, err := retriever.Retrieve(ctx, q.query, RetrieveOptions{TopK: 3})
		if err != nil {
			t.Fatal(err)
		}
		ranked := make([]string, len(hits))
		for i, hit := range hits {
			ranked[i] = hit.ID
		}
		if len(ranked) == 0 || ranked[0] != q.wantFirst {
			t.Fatalf("query %q ranking=%v want %s pertama", q.query, ranked, q.wantFirst)
		}
		recallSum += RecallAtK(ranked, q.relevant, 1)
		precisionSum += PrecisionAtK(ranked, q.relevant, 1)
		rrSum += ReciprocalRank(ranked, q.relevant)
	}
	n := float64(len(queries))
	if recallSum/n != 1 || precisionSum/n != 1 || rrSum/n != 1 {
		t.Fatalf("mean recall@1=%v precision@1=%v rr=%v want 1/1/1", recallSum/n, precisionSum/n, rrSum/n)
	}
}
