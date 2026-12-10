package rag

import (
	"context"
	"errors"
	"fmt"
	"io"
	"sort"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// ErrDocumentNotFound dikembalikan store untuk dokumen/revisi yang tidak
// ada atau milik tenant lain.
var ErrDocumentNotFound = errors.New("gotorch: rag document not found")

// DocumentStore menyimpan source, document, revision, dan chunk dalam
// memori dengan lifecycle versi eksplisit. Store ini adalah referensi
// in-memory; persistensi adalah tanggung jawab adapter aplikasi di
// belakang kontrak yang sama.
//
// Semantik penting:
//   - Re-ingesti konten yang sama menghasilkan revisi yang sama
//     (deduplikasi oleh digest) dan mengembalikan Deduplicated=true.
//   - Revisi lama tetap dapat dibaca sampai dihapus eksplisit.
//   - DeleteDocument/DeleteRevision tidak menyentuh VectorStore eksternal;
//     pemanggil menghapus vektor chunk secara eksplisit bila perlu.
type DocumentStore struct {
	mu        sync.RWMutex
	sources   map[string]Source
	documents map[string]*Document // documentID -> document
	revisions map[string]*Revision // revisionID -> revision
	chunks    map[string][]Chunk   // revisionID -> chunks terurut Index
	current   map[string]string    // documentID -> revisionID terbaru
	seq       map[string]uint64    // revisionID -> nomor urut ingestion
	nextSeq   uint64
}

// NewDocumentStore membuat store dokumen in-memory kosong.
func NewDocumentStore() *DocumentStore {
	return &DocumentStore{
		sources:   map[string]Source{},
		documents: map[string]*Document{},
		revisions: map[string]*Revision{},
		chunks:    map[string][]Chunk{},
		current:   map[string]string{},
		seq:       map[string]uint64{},
	}
}

func ctxErr(ctx context.Context) error {
	if ctx == nil {
		return errs.ErrInvalidArgument
	}
	return ctx.Err()
}

// PutSource mendaftarkan source. ID yang sudah ada dengan identitas
// berbeda ditolak.
func (s *DocumentStore) PutSource(ctx context.Context, source Source) error {
	if err := ctxErr(ctx); err != nil {
		return err
	}
	if err := source.Validate(); err != nil {
		return err
	}
	if err := enforceTenantValue(ctx, source.TenantID); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if existing, ok := s.sources[source.ID]; ok {
		if existing != source {
			return fmt.Errorf("%w: source %q already exists with different identity", errs.ErrInvalidState, source.ID)
		}
		return nil
	}
	s.sources[source.ID] = source
	return nil
}

// IngestResult adalah hasil ingest ke store termasuk status deduplikasi.
type IngestStoreResult struct {
	Document     *Document
	Revision     *Revision
	Chunks       []Chunk
	Deduplicated bool
}

// IngestDocument meng-ingest satu sumber ke store. Source harus sudah
// terdaftar lewat PutSource; bila opts.TenantID diisi harus sama dengan
// tenant source. Konten yang identik dengan revisi yang sudah ada
// mengembalikan revisi lama dengan Deduplicated=true tanpa membuat
// revisi baru.
func (s *DocumentStore) IngestDocument(ctx context.Context, reader io.Reader, opts IngestOptions) (*IngestStoreResult, error) {
	if err := ctxErr(ctx); err != nil {
		return nil, err
	}
	s.mu.RLock()
	source, ok := s.sources[opts.SourceID]
	s.mu.RUnlock()
	if !ok {
		return nil, fmt.Errorf("%w: source %q not registered", errs.ErrInvalidArgument, opts.SourceID)
	}
	if opts.TenantID != "" && source.TenantID != "" && opts.TenantID != source.TenantID {
		return nil, fmt.Errorf("%w: tenant mismatch for source %q", errs.ErrInvalidState, opts.SourceID)
	}
	if opts.MediaType != "" && opts.MediaType != source.MediaType {
		return nil, fmt.Errorf("%w: media type %q does not match source %q", errs.ErrInvalidArgument, opts.MediaType, source.ID)
	}
	if opts.MediaType == "" {
		opts.MediaType = source.MediaType
	}
	if opts.TenantID == "" {
		opts.TenantID = source.TenantID
	}
	if err := enforceTenantValue(ctx, opts.TenantID); err != nil {
		return nil, err
	}
	result, err := Ingest(ctx, reader, opts)
	if err != nil {
		return nil, err
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if existingDoc, exists := s.documents[result.Document.ID]; exists {
		if existingDoc.SourceID != result.Document.SourceID {
			return nil, fmt.Errorf("%w: document %q already belongs to source %q", errs.ErrInvalidState, result.Document.ID, existingDoc.SourceID)
		}
	} else {
		doc := *result.Document
		s.documents[doc.ID] = &doc
	}
	docOut := cloneDocument(s.documents[result.Document.ID])
	if existingRev, exists := s.revisions[result.Revision.ID]; exists {
		revOut := *existingRev
		return &IngestStoreResult{
			Document:     docOut,
			Revision:     &revOut,
			Chunks:       cloneChunks(s.chunks[result.Revision.ID]),
			Deduplicated: true,
		}, nil
	}
	rev := *result.Revision
	s.revisions[rev.ID] = &rev
	s.chunks[rev.ID] = cloneChunks(result.Chunks)
	s.nextSeq++
	s.seq[rev.ID] = s.nextSeq
	s.current[result.Document.ID] = rev.ID
	revOut := rev
	return &IngestStoreResult{
		Document:     docOut,
		Revision:     &revOut,
		Chunks:       cloneChunks(s.chunks[rev.ID]),
		Deduplicated: false,
	}, nil
}

// cloneDocument mengembalikan salinan Document (struct datar string;
// salinan nilai sudah merupakan deep copy yang cukup).
func cloneDocument(doc *Document) *Document {
	if doc == nil {
		return nil
	}
	out := *doc
	return &out
}

// cloneChunks menyalin slice chunk beserta map Metadata tiap chunk
// agar pemanggil tidak dapat mengubah state internal store (dan
// sebaliknya) lewat map yang sama.
func cloneChunks(chunks []Chunk) []Chunk {
	if chunks == nil {
		return nil
	}
	out := make([]Chunk, len(chunks))
	for i, chunk := range chunks {
		out[i] = chunk
		out[i].Metadata = cloneMetadata(chunk.Metadata)
	}
	return out
}

func (s *DocumentStore) revisionForTenant(tenantID, revisionID string) (*Revision, error) {
	rev, ok := s.revisions[revisionID]
	if !ok || (tenantID != "" && rev.TenantID != tenantID) {
		return nil, fmt.Errorf("%w: revision %q", ErrDocumentNotFound, revisionID)
	}
	return rev, nil
}

// Chunks mengembalikan chunk satu revisi terurut Index untuk tenant itu.
func (s *DocumentStore) Chunks(ctx context.Context, tenantID, revisionID string) ([]Chunk, error) {
	if err := ctxErr(ctx); err != nil {
		return nil, err
	}
	if err := enforceTenantArg(ctx, tenantID); err != nil {
		return nil, err
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	if _, err := s.revisionForTenant(tenantID, revisionID); err != nil {
		return nil, err
	}
	return cloneChunks(s.chunks[revisionID]), nil
}

// Revisions mengembalikan semua revisi satu dokumen terurut urutan ingest.
func (s *DocumentStore) Revisions(ctx context.Context, tenantID, documentID string) ([]Revision, error) {
	if err := ctxErr(ctx); err != nil {
		return nil, err
	}
	if err := enforceTenantArg(ctx, tenantID); err != nil {
		return nil, err
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	doc, ok := s.documents[documentID]
	if !ok || (tenantID != "" && doc.TenantID != tenantID) {
		return nil, fmt.Errorf("%w: document %q", ErrDocumentNotFound, documentID)
	}
	var out []Revision
	for _, rev := range s.revisions {
		if rev.DocumentID == documentID {
			out = append(out, *rev)
		}
	}
	sort.Slice(out, func(i, j int) bool { return s.seq[out[i].ID] < s.seq[out[j].ID] })
	return out, nil
}

// CurrentRevision mengembalikan revisi terbaru satu dokumen.
func (s *DocumentStore) CurrentRevision(ctx context.Context, tenantID, documentID string) (*Revision, error) {
	if err := ctxErr(ctx); err != nil {
		return nil, err
	}
	if err := enforceTenantArg(ctx, tenantID); err != nil {
		return nil, err
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	doc, ok := s.documents[documentID]
	if !ok || (tenantID != "" && doc.TenantID != tenantID) {
		return nil, fmt.Errorf("%w: document %q", ErrDocumentNotFound, documentID)
	}
	revID := s.current[documentID]
	rev, err := s.revisionForTenant(tenantID, revID)
	if err != nil {
		return nil, err
	}
	out := *rev
	return &out, nil
}

// DeleteRevision menghapus satu revisi beserta chunk-nya. Bila revisi yang
// dihapus adalah revisi terkini, penunjuk terkini dikembalikan ke revisi
// tersisa terbaru (atau dihapus bila tidak ada).
func (s *DocumentStore) DeleteRevision(ctx context.Context, tenantID, revisionID string) error {
	if err := ctxErr(ctx); err != nil {
		return err
	}
	if err := enforceTenantArg(ctx, tenantID); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	rev, err := s.revisionForTenant(tenantID, revisionID)
	if err != nil {
		return err
	}
	delete(s.revisions, revisionID)
	delete(s.chunks, revisionID)
	delete(s.seq, revisionID)
	if s.current[rev.DocumentID] == revisionID {
		var newest *Revision
		var newestSeq uint64
		for id, candidate := range s.revisions {
			if candidate.DocumentID == rev.DocumentID && s.seq[id] > newestSeq {
				newest, newestSeq = candidate, s.seq[id]
			}
		}
		if newest == nil {
			delete(s.current, rev.DocumentID)
		} else {
			s.current[rev.DocumentID] = newest.ID
		}
	}
	return nil
}

// DeleteDocument menghapus dokumen beserta seluruh revisi dan chunk-nya.
func (s *DocumentStore) DeleteDocument(ctx context.Context, tenantID, documentID string) error {
	if err := ctxErr(ctx); err != nil {
		return err
	}
	if err := enforceTenantArg(ctx, tenantID); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	doc, ok := s.documents[documentID]
	if !ok || (tenantID != "" && doc.TenantID != tenantID) {
		return fmt.Errorf("%w: document %q", ErrDocumentNotFound, documentID)
	}
	for revID, rev := range s.revisions {
		if rev.DocumentID == documentID {
			delete(s.revisions, revID)
			delete(s.chunks, revID)
			delete(s.seq, revID)
		}
	}
	delete(s.documents, documentID)
	delete(s.current, documentID)
	return nil
}

// ReindexRevision meng-embed ulang chunk satu revisi ke vector store.
// Mengembalikan jumlah chunk terindeks.
func (s *DocumentStore) ReindexRevision(ctx context.Context, revisionID string, embedder Embedder, store VectorStore) (int, error) {
	if err := ctxErr(ctx); err != nil {
		return 0, err
	}
	s.mu.RLock()
	rev, err := s.revisionForTenant("", revisionID)
	s.mu.RUnlock()
	if err != nil {
		return 0, err
	}
	if err := enforceTenantValue(ctx, rev.TenantID); err != nil {
		return 0, err
	}
	chunks, err := s.Chunks(ctx, rev.TenantID, revisionID)
	if err != nil {
		return 0, err
	}
	records := make([]TextRecord, len(chunks))
	for i, chunk := range chunks {
		records[i] = chunk.TextRecord()
	}
	return IndexTexts(ctx, embedder, store, records)
}

// ReindexDocument meng-embed ulang revisi terkini satu dokumen.
func (s *DocumentStore) ReindexDocument(ctx context.Context, tenantID, documentID string, embedder Embedder, store VectorStore) (int, error) {
	rev, err := s.CurrentRevision(ctx, tenantID, documentID)
	if err != nil {
		return 0, err
	}
	return s.ReindexRevision(ctx, rev.ID, embedder, store)
}
