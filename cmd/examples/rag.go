package main

import (
	"context"
	"fmt"
	"hash/fnv"
	"io"
	"math"
	"strings"

	"github.com/adhitiad/gotorch/src/rag"
)

// lexicalEmbedder adalah embedder leksikal kecil yang dipasok contoh ini
// lewat rag.FuncEmbedder: setiap kata dipetakan deterministik ke satu
// dimensi dan vektor dinormalisasi. Ini titik adapter yang sama yang
// dipakai embedder model lokal/remote produksi — contoh ini sengaja tidak
// mengklaim kualitas semantik.
type lexicalEmbedder struct{ dimension int }

func (e lexicalEmbedder) metadata() rag.EmbeddingMetadata {
	return rag.EmbeddingMetadata{Model: "example-lexical", Version: "1", Dimension: e.dimension, Metric: rag.MetricCosine}
}

func (e lexicalEmbedder) embed(text string) []float32 {
	vec := make([]float32, e.dimension)
	for _, token := range strings.FieldsFunc(strings.ToLower(text), func(r rune) bool {
		return !(r >= 'a' && r <= 'z' || r >= '0' && r <= '9')
	}) {
		h := fnv.New32a()
		_, _ = h.Write([]byte(token))
		vec[int(h.Sum32()%uint32(e.dimension))]++
	}
	norm := 0.0
	for _, v := range vec {
		norm += float64(v) * float64(v)
	}
	norm = math.Sqrt(norm)
	if norm > 0 {
		for i := range vec {
			vec[i] = float32(float64(vec[i]) / norm)
		}
		return vec
	}
	vec[0] = 1 // teks tanpa kata: vektor nol ditolak index cosine
	return vec
}

func (e lexicalEmbedder) asEmbedder() *rag.FuncEmbedder {
	return &rag.FuncEmbedder{
		Meta: e.metadata(),
		Fn: func(_ context.Context, texts []string) ([][]float32, error) {
			out := make([][]float32, len(texts))
			for i, text := range texts {
				out[i] = e.embed(text)
			}
			return out, nil
		},
	}
}

// runRAG adalah contoh RAG ter-grounded T16.7: ingest dokumen terbatas ->
// chunk dengan provenance -> indeks exact -> RAGChain dengan model
// deterministik contoh. Seluruhnya lokal; embedder contoh adalah adapter
// aplikasi, bukan dependensi inti rag.
func runRAG(out io.Writer) error {
	ctx := context.Background()
	const tenantID = "demo"

	store := rag.NewDocumentStore()
	source := rag.Source{ID: "demo-src", URI: "memory://demo-src", TenantID: tenantID, MediaType: rag.MediaTextPlain}
	if err := store.PutSource(ctx, source); err != nil {
		return err
	}
	content := "Cats are small domesticated mammals. They sleep for most of the day."
	limits := rag.DefaultIngestionLimits()
	limits.MaxChunkBytes = 512
	result, err := store.IngestDocument(ctx, strings.NewReader(content), rag.IngestOptions{
		SourceID: "demo-src", DocumentID: "demo-doc", TenantID: tenantID, Limits: limits,
	})
	if err != nil {
		return err
	}

	embedder := lexicalEmbedder{dimension: 64}.asEmbedder()
	index, err := rag.NewExactIndex(64, rag.MetricCosine)
	if err != nil {
		return err
	}
	indexed, err := store.ReindexDocument(ctx, tenantID, "demo-doc", embedder, index)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(out, "stage=1 document=%s revision=%s chunks=%d indexed=%d\n",
		result.Document.ID, result.Revision.ID, len(result.Chunks), indexed); err != nil {
		return err
	}

	byID := make(map[string]string, len(result.Chunks))
	for _, chunk := range result.Chunks {
		byID[chunk.ID] = chunk.Text
	}
	chain := &rag.RAGChain{
		Retriever: &rag.Retriever{Embedder: embedder, Store: index},
		ChunkText: func(_ context.Context, hit rag.SearchHit) (string, error) {
			text, ok := byID[hit.Metadata["chunk_id"]]
			if !ok {
				return "", fmt.Errorf("chunk %q tidak ditemukan", hit.Metadata["chunk_id"])
			}
			return text, nil
		},
		// Model deterministik contoh: menjawab dari konteks, bukan layanan model nyata.
		Model: func(_ context.Context, prompt string) (string, error) {
			if strings.Contains(prompt, "Cats are small domesticated mammals") {
				return "Cats are small domesticated mammals.", nil
			}
			return "I do not know.", nil
		},
		TopK:    1,
		Filters: map[string]string{"tenant_id": tenantID},
	}
	answer, err := chain.Run(ctx, "Are cats mammals?")
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(out, "stage=2 answer=%q abstained=%t hits=%d\n", answer.Text, answer.Abstained, answer.Hits); err != nil {
		return err
	}
	for _, citation := range answer.Citations {
		if _, err := fmt.Fprintf(out, "stage=3 citation chunk=%s document=%s revision=%s span=%d:%d\n",
			citation.ChunkID, citation.DocumentID, citation.RevisionID, citation.StartByte, citation.EndByte); err != nil {
			return err
		}
	}
	grounding := rag.CheckGrounding(answer)
	_, err = fmt.Fprintf(out, "stage=4 grounding=%s claims=%d\n", grounding.Status, grounding.Claims)
	return err
}
