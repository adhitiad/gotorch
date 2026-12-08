package rag

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"strings"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func ingestOpts() IngestOptions {
	limits := DefaultIngestionLimits()
	limits.MaxChunkBytes = 64
	limits.ChunkOverlapBytes = 16
	return IngestOptions{
		SourceID: "src1", DocumentID: "doc1", TenantID: "t1",
		MediaType: MediaTextPlain, Limits: limits,
	}
}

func TestIngestDeterministicSpansAndDigests(t *testing.T) {
	content := strings.Repeat("The quick brown fox jumps over the lazy dog. ", 30)
	opts := ingestOpts()
	result, err := Ingest(context.Background(), strings.NewReader(content), opts)
	if err != nil {
		t.Fatalf("Ingest: %v", err)
	}
	sum := sha256.Sum256([]byte(content))
	wantDigest := hex.EncodeToString(sum[:])
	if result.Revision.Digest != wantDigest {
		t.Fatalf("revision digest=%s want %s", result.Revision.Digest, wantDigest)
	}
	wantRevID := "doc1@" + wantDigest[:12]
	if result.Revision.ID != wantRevID {
		t.Fatalf("revision id=%s want %s", result.Revision.ID, wantRevID)
	}
	if len(result.Chunks) < 3 {
		t.Fatalf("chunks=%d want >=3", len(result.Chunks))
	}
	for i, chunk := range result.Chunks {
		if chunk.Text != content[chunk.Provenance.StartByte:chunk.Provenance.EndByte] {
			t.Fatalf("chunk %d teks tidak sama dengan span sumber", i)
		}
		chunkSum := sha256.Sum256([]byte(chunk.Text))
		if chunk.Digest != hex.EncodeToString(chunkSum[:]) {
			t.Fatalf("chunk %d digest salah", i)
		}
		if int64(len(chunk.Text)) > 64 {
			t.Fatalf("chunk %d bytes=%d melebihi batas 64", i, len(chunk.Text))
		}
		if i > 0 && chunk.Provenance.StartByte <= result.Chunks[i-1].Provenance.StartByte {
			t.Fatalf("span chunk %d tidak maju", i)
		}
		if chunk.Provenance.RevisionID != wantRevID || chunk.Provenance.DocumentID != "doc1" {
			t.Fatalf("provenance chunk %d salah: %+v", i, chunk.Provenance)
		}
	}
	// Determinisme: ingest ulang menghasilkan ID dan chunk yang sama persis.
	again, err := Ingest(context.Background(), strings.NewReader(content), opts)
	if err != nil {
		t.Fatal(err)
	}
	if again.Revision.ID != result.Revision.ID || len(again.Chunks) != len(result.Chunks) {
		t.Fatal("ingest ulang tidak deterministik")
	}
	for i := range result.Chunks {
		if again.Chunks[i].ID != result.Chunks[i].ID || again.Chunks[i].Text != result.Chunks[i].Text {
			t.Fatalf("chunk %d tidak deterministik", i)
		}
	}
}

func TestIngestLimitsAndValidation(t *testing.T) {
	ctx := context.Background()
	opts := ingestOpts()

	opts.Limits.MaxSourceBytes = 8
	if _, err := Ingest(ctx, strings.NewReader("hello world, this is longer"), opts); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("oversize err=%v want ErrResourceExhausted", err)
	}

	opts = ingestOpts()
	if _, err := Ingest(ctx, strings.NewReader("\xff\xfe invalid"), opts); !errors.Is(err, errs.ErrInvalidSerialization) {
		t.Fatalf("invalid utf8 err=%v want ErrInvalidSerialization", err)
	}

	opts = ingestOpts()
	opts.MediaType = "application/pdf"
	if _, err := Ingest(ctx, strings.NewReader("hello"), opts); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("media type err=%v want ErrUnsupportedOperation", err)
	}

	opts = ingestOpts()
	opts.Limits.MaxChunks = 1
	long := strings.Repeat("word ", 200)
	if _, err := Ingest(ctx, strings.NewReader(long), opts); !errors.Is(err, errs.ErrResourceExhausted) {
		t.Fatalf("chunk count err=%v want ErrResourceExhausted", err)
	}

	opts = ingestOpts()
	if _, err := Ingest(ctx, strings.NewReader(""), opts); err == nil {
		t.Fatal("sumber kosong harus ditolak")
	}
}

func TestDocumentStoreLifecycleDedupRevisionDelete(t *testing.T) {
	ctx := context.Background()
	store := NewDocumentStore()
	if err := store.PutSource(ctx, Source{ID: "src1", URI: "mem://src1", TenantID: "t1", MediaType: MediaTextPlain}); err != nil {
		t.Fatal(err)
	}
	opts := ingestOpts()

	first, err := store.IngestDocument(ctx, strings.NewReader("alpha beta gamma delta epsilon zeta eta theta"), opts)
	if err != nil {
		t.Fatalf("IngestDocument pertama: %v", err)
	}
	if first.Deduplicated {
		t.Fatal("ingest pertama tidak boleh dedup")
	}
	again, err := store.IngestDocument(ctx, strings.NewReader("alpha beta gamma delta epsilon zeta eta theta"), opts)
	if err != nil {
		t.Fatal(err)
	}
	if !again.Deduplicated || again.Revision.ID != first.Revision.ID {
		t.Fatalf("dedup=%v rev=%s want true/%s", again.Deduplicated, again.Revision.ID, first.Revision.ID)
	}

	second, err := store.IngestDocument(ctx, strings.NewReader("one two three four five six seven eight nine ten"), opts)
	if err != nil {
		t.Fatal(err)
	}
	if second.Revision.ID == first.Revision.ID {
		t.Fatal("konten berbeda harus membuat revisi baru")
	}
	revisions, err := store.Revisions(ctx, "t1", "doc1")
	if err != nil || len(revisions) != 2 || revisions[0].ID != first.Revision.ID || revisions[1].ID != second.Revision.ID {
		t.Fatalf("revisions=%+v err=%v want [v1 v2]", revisions, err)
	}
	current, err := store.CurrentRevision(ctx, "t1", "doc1")
	if err != nil || current.ID != second.Revision.ID {
		t.Fatalf("current=%+v err=%v want v2", current, err)
	}
	// Revisi lama tetap dapat dibaca (traceability historis).
	oldChunks, err := store.Chunks(ctx, "t1", first.Revision.ID)
	if err != nil || len(oldChunks) == 0 {
		t.Fatalf("chunks v1=%d err=%v", len(oldChunks), err)
	}
	// Isolasi tenant pada semua bacaan.
	if _, err := store.Chunks(ctx, "t2", first.Revision.ID); !errors.Is(err, ErrDocumentNotFound) {
		t.Fatalf("chunks tenant salah err=%v want ErrDocumentNotFound", err)
	}
	if _, err := store.Revisions(ctx, "t2", "doc1"); !errors.Is(err, ErrDocumentNotFound) {
		t.Fatalf("revisions tenant salah err=%v want ErrDocumentNotFound", err)
	}

	if err := store.DeleteRevision(ctx, "t1", second.Revision.ID); err != nil {
		t.Fatal(err)
	}
	current, _ = store.CurrentRevision(ctx, "t1", "doc1")
	if current.ID != first.Revision.ID {
		t.Fatalf("current setelah delete v2=%s want v1", current.ID)
	}
	if err := store.DeleteDocument(ctx, "t1", "doc1"); err != nil {
		t.Fatal(err)
	}
	if _, err := store.Revisions(ctx, "t1", "doc1"); !errors.Is(err, ErrDocumentNotFound) {
		t.Fatalf("revisions setelah delete err=%v want ErrDocumentNotFound", err)
	}
}

func TestDocumentStoreIngestRequiresRegisteredSource(t *testing.T) {
	ctx := context.Background()
	store := NewDocumentStore()
	if _, err := store.IngestDocument(ctx, strings.NewReader("hello world"), ingestOpts()); err == nil {
		t.Fatal("ingest tanpa source terdaftar harus gagal")
	}
	if err := store.PutSource(ctx, Source{ID: "src1", URI: "mem://src1", TenantID: "t1", MediaType: MediaTextPlain}); err != nil {
		t.Fatal(err)
	}
	opts := ingestOpts()
	opts.TenantID = "t2"
	if _, err := store.IngestDocument(ctx, strings.NewReader("hello world"), opts); err == nil {
		t.Fatal("tenant tidak cocok dengan source harus gagal")
	}
}

func TestReindexDocumentSearchable(t *testing.T) {
	ctx := context.Background()
	store := NewDocumentStore()
	if err := store.PutSource(ctx, Source{ID: "src1", URI: "mem://src1", TenantID: "t1", MediaType: MediaMarkdown}); err != nil {
		t.Fatal(err)
	}
	opts := ingestOpts()
	opts.MediaType = MediaMarkdown
	content := "# Title\n\nCats are small domesticated mammals. Dogs are loyal animals. Birds can fly south for winter. Fish live in water and swim."
	result, err := store.IngestDocument(ctx, strings.NewReader(content), opts)
	if err != nil {
		t.Fatalf("IngestDocument: %v", err)
	}
	embedder, err := NewHashEmbedder(8, MetricCosine)
	if err != nil {
		t.Fatal(err)
	}
	idx, err := NewExactIndex(8, MetricCosine)
	if err != nil {
		t.Fatal(err)
	}
	indexed, err := store.ReindexDocument(ctx, "t1", "doc1", embedder, idx)
	if err != nil {
		t.Fatalf("ReindexDocument: %v", err)
	}
	if indexed != len(result.Chunks) {
		t.Fatalf("indexed=%d want %d chunks", indexed, len(result.Chunks))
	}
	retriever := &Retriever{Embedder: embedder, Store: idx}
	firstChunkText := result.Chunks[0].Text
	hits, err := retriever.Retrieve(ctx, firstChunkText, RetrieveOptions{Filters: map[string]string{"tenant_id": "t1"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) == 0 || hits[0].ID != result.Chunks[0].ID {
		t.Fatalf("hits=%+v want chunk pertama %s", hits, result.Chunks[0].ID)
	}
	if hits[0].Metadata["revision_id"] != result.Revision.ID {
		t.Fatalf("hit metadata revision=%q want %s", hits[0].Metadata["revision_id"], result.Revision.ID)
	}
}
