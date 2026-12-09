package rag

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/identity"
)

func ragTenantCtx(t *testing.T, tenant string) context.Context {
	t.Helper()
	p := identity.Principal{
		Kind:       identity.PrincipalClient,
		ID:         "key-1",
		TenantID:   identity.TenantID(tenant),
		AuthMethod: identity.AuthAPIKey,
	}
	ctx, err := identity.WithPrincipal(context.Background(), p)
	if err != nil {
		t.Fatalf("WithPrincipal: %v", err)
	}
	return ctx
}

func TestDocumentStorePrincipalIsolation(t *testing.T) {
	ctx := context.Background()
	ctxA := ragTenantCtx(t, "t1")
	ctxB := ragTenantCtx(t, "t2")
	store := NewDocumentStore()
	if err := store.PutSource(ctx, Source{ID: "src1", URI: "mem://src1", TenantID: "t1", MediaType: MediaTextPlain}); err != nil {
		t.Fatal(err)
	}
	first, err := store.IngestDocument(ctx, strings.NewReader("alpha beta gamma delta"), ingestOpts())
	if err != nil {
		t.Fatalf("IngestDocument: %v", err)
	}
	revID := first.Revision.ID

	if _, err := store.Chunks(ctxB, "t1", revID); !errors.Is(err, errs.ErrTenantMismatch) {
		t.Fatalf("Chunks tenant lain err=%v, ingin ErrTenantMismatch", err)
	}
	if _, err := store.Chunks(ctxA, "t2", revID); !errors.Is(err, errs.ErrTenantMismatch) {
		t.Fatalf("Chunks argumen tenant salah err=%v, ingin ErrTenantMismatch", err)
	}
	if _, err := store.Chunks(ctxA, "t1", revID); err != nil {
		t.Fatalf("Chunks pemilik harus boleh: %v", err)
	}
	if _, err := store.Revisions(ctxB, "t1", "doc1"); !errors.Is(err, errs.ErrTenantMismatch) {
		t.Fatalf("Revisions tenant lain err=%v, ingin ErrTenantMismatch", err)
	}
	if err := store.DeleteDocument(ctxB, "t1", "doc1"); !errors.Is(err, errs.ErrTenantMismatch) {
		t.Fatalf("DeleteDocument tenant lain err=%v, ingin ErrTenantMismatch", err)
	}
	if _, err := store.CurrentRevision(ctxA, "t1", "doc1"); err != nil {
		t.Fatalf("dokumen harus tetap ada sesudah delete lintas tenant ditolak: %v", err)
	}
	if err := store.DeleteDocument(ctxA, "t1", "doc1"); err != nil {
		t.Fatalf("DeleteDocument pemilik: %v", err)
	}
	if _, err := store.Chunks(ctxA, "t1", revID); !errors.Is(err, ErrDocumentNotFound) {
		t.Fatalf("chunks sesudah delete err=%v, ingin ErrDocumentNotFound", err)
	}
	if err := store.PutSource(ctxB, Source{ID: "src-x", URI: "mem://x", TenantID: "t1", MediaType: MediaTextPlain}); !errors.Is(err, errs.ErrTenantMismatch) {
		t.Fatalf("PutSource tenant lain err=%v, ingin ErrTenantMismatch", err)
	}
}

func TestRetrieverPrincipalScope(t *testing.T) {
	ctxA := ragTenantCtx(t, "t1")
	ctxB := ragTenantCtx(t, "t2")
	embedder, err := NewHashEmbedder(8, MetricCosine)
	if err != nil {
		t.Fatal(err)
	}
	idx := mustIndex(t, 8, MetricCosine)
	if _, err := IndexTexts(context.Background(), embedder, idx, []TextRecord{
		{ID: "doc-a", Text: "cats are animals", Metadata: map[string]string{"tenant_id": "t1"}},
		{ID: "doc-c", Text: "cats are animals", Metadata: map[string]string{"tenant_id": "t2"}},
	}); err != nil {
		t.Fatal(err)
	}
	retriever := &Retriever{Embedder: embedder, Store: idx}

	hits, err := retriever.Retrieve(ctxA, "cats are animals", RetrieveOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for _, hit := range hits {
		if hit.Metadata["tenant_id"] != "t1" {
			t.Fatalf("principal t1 menerima hit tenant lain: %+v", hits)
		}
	}
	if len(hits) == 0 {
		t.Fatal("principal t1 harus menerima hit miliknya tanpa filter eksplisit")
	}

	hits, err = retriever.Retrieve(ctxB, "cats are animals", RetrieveOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for _, hit := range hits {
		if hit.Metadata["tenant_id"] != "t2" {
			t.Fatalf("principal t2 menerima hit tenant lain: %+v", hits)
		}
	}

	if _, err := retriever.Retrieve(ctxA, "cats", RetrieveOptions{Filters: map[string]string{"tenant_id": "t2"}}); !errors.Is(err, errs.ErrTenantMismatch) {
		t.Fatalf("filter tenant lain err=%v, ingin ErrTenantMismatch", err)
	}
}

type ignoringStore struct{ hits []SearchHit }

func (s ignoringStore) Upsert(context.Context, VectorRecord) error { return nil }
func (s ignoringStore) Delete(context.Context, string) error       { return nil }
func (s ignoringStore) Len() int                                   { return len(s.hits) }
func (s ignoringStore) Search(context.Context, []float32, SearchOptions) ([]SearchHit, error) {
	return s.hits, nil
}

func TestRetrieverPostFilterDropsCrossTenantHits(t *testing.T) {
	ctxA := ragTenantCtx(t, "t1")
	embedder, err := NewHashEmbedder(8, MetricCosine)
	if err != nil {
		t.Fatal(err)
	}
	store := ignoringStore{hits: []SearchHit{
		{ID: "foreign", Metadata: map[string]string{"tenant_id": "t2"}},
		{ID: "own", Metadata: map[string]string{"tenant_id": "t1"}},
	}}
	retriever := &Retriever{Embedder: embedder, Store: store}
	hits, err := retriever.Retrieve(ctxA, "cats", RetrieveOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) != 1 || hits[0].ID != "own" {
		t.Fatalf("post-filter harus membuang hit lintas tenant: %+v", hits)
	}
}
