package rag_test

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/rag"
)

func ExampleExactIndex_Search() {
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
	fmt.Printf("%s %.2f\n", hits[0].ID, hits[0].Score)
	// Output: a 1.00
}
