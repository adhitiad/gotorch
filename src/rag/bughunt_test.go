package rag

import (
	"context"
	"strings"
	"testing"
)

// Bug hunt: cabang Parallel yang panic harus menjadi error hasil,
// bukan goroutine panic tak terpulihkan yang membunuh proses.
func TestBughuntParallelPanickingBranchReturnsError(t *testing.T) {
	parallel, err := Parallel(map[string]Runnable{
		"boom": RunnableFunc(func(_ context.Context, _ any) (any, error) {
			panic("branch boom")
		}),
		"ok": RunnableFunc(func(_ context.Context, in any) (any, error) { return in, nil }),
	}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := parallel.Run(context.Background(), nil); err == nil {
		t.Fatal("panicking branch must surface as error, not process panic")
	}
}

// Bug hunt: chunk yang dikembalikan store adalah salinan dalam —
// mutasi map Metadata oleh pemanggil tidak boleh mengubah state
// internal (tenant hasil mutasi tidak boleh bocor ke pembacaan ulang).
func TestBughuntDocumentStoreChunksAreIsolatedCopies(t *testing.T) {
	ctx := context.Background()
	store := NewDocumentStore()
	source := Source{ID: "src-1", URI: "memory://doc-1", TenantID: "tenant-a", MediaType: MediaTextPlain}
	if err := store.PutSource(ctx, source); err != nil {
		t.Fatal(err)
	}
	result, err := store.IngestDocument(ctx, strings.NewReader("hello world this is a test document for chunking"), IngestOptions{SourceID: "src-1", DocumentID: "doc-1"})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Chunks) == 0 {
		t.Fatal("no chunks ingested")
	}
	result.Chunks[0].Metadata["tenant_id"] = "attacker"

	fetched, err := store.Chunks(ctx, "tenant-a", result.Revision.ID)
	if err != nil {
		t.Fatal(err)
	}
	if fetched[0].Metadata["tenant_id"] != "tenant-a" {
		t.Fatalf("stored chunk metadata mutated via returned copy: %v", fetched[0].Metadata)
	}
	// Mutasi pada hasil Chunks() juga tidak boleh bocor.
	fetched[0].Metadata["tenant_id"] = "attacker2"
	again, err := store.Chunks(ctx, "tenant-a", result.Revision.ID)
	if err != nil {
		t.Fatal(err)
	}
	if again[0].Metadata["tenant_id"] != "tenant-a" {
		t.Fatalf("stored chunk metadata mutated via Chunks() copy: %v", again[0].Metadata)
	}
}
