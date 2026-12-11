package rag

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/observability"
)

// RetrievalBudget membatasi satu operasi retrieval secara eksplisit.
// Nilai nol berarti tanpa batas pada dimensi tersebut.
type RetrievalBudget struct {
	// MaxTopK menolak permintaan TopK yang lebih besar darinya.
	MaxTopK int
	// MaxScanned membatasi kandidat yang lolos filter sebelum scoring.
	MaxScanned int64
	// MaxElapsed membatasi durasi embedding + search + rerank.
	MaxElapsed time.Duration
}

// Validate memeriksa nilai budget tidak negatif.
func (b RetrievalBudget) Validate() error {
	if b.MaxTopK < 0 || b.MaxScanned < 0 {
		return fmt.Errorf("%w: retrieval budget values must be non-negative", errs.ErrInvalidArgument)
	}
	if b.MaxElapsed < 0 {
		return fmt.Errorf("%w: retrieval budget elapsed must be non-negative", errs.ErrInvalidArgument)
	}
	return nil
}

// Reranker menyusun ulang hasil pencarian awal. Implementasi menerima
// query teks asli dan daftar hit; hasilnya dipercaya sebagai urutan baru
// (dipotong ke TopK yang diminta).
type Reranker interface {
	Rerank(ctx context.Context, query string, hits []SearchHit) ([]SearchHit, error)
}

// RetrieveOptions mengontrol satu Retrieve.
type RetrieveOptions struct {
	TopK    int
	Filters map[string]string
	Rerank  bool
}

// Retriever adalah jalur retrieval baca-saja: embed query, verifikasi
// kompatibilitas sebelum search, cari exact pada store, lalu opsional
// rerank.
type Retriever struct {
	Embedder Embedder
	Store    VectorStore
	Budget   RetrievalBudget
	Reranker Reranker
	// Tracer, bila diisi, merekam span retrieval untuk pekerjaan
	// embed+search+rerank. Untuk pemakaian lewat RAGChain, pasang tracer
	// pada chain (yang meneruskan konteks span ke pemanggilan model)
	// atau pada retriever ini — memasang keduanya menghasilkan span
	// retrieval bersarang.
	Tracer *observability.Tracer
}

func checkStoreCompatibility(store VectorStore, meta EmbeddingMetadata) error {
	if dimmer, ok := store.(interface{ Dimension() int }); ok && dimmer.Dimension() != meta.Dimension {
		return fmt.Errorf("%w: embedding dimension %d incompatible with vector store dimension %d", errs.ErrInvalidArgument, meta.Dimension, dimmer.Dimension())
	}
	if metricer, ok := store.(interface{ Metric() Metric }); ok && metricer.Metric() != meta.Metric {
		return fmt.Errorf("%w: embedding metric %q incompatible with vector store metric %q", errs.ErrInvalidArgument, meta.Metric, metricer.Metric())
	}
	return nil
}

// Retrieve menjalankan satu retrieval teks. Inkompatibilitas embedding
// (dimensi/metrik indeks) dan dimensi hasil embedder gagal sebelum search.
func (r *Retriever) Retrieve(ctx context.Context, query string, opts RetrieveOptions) (hits []SearchHit, err error) {
	if ctx == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if r == nil || r.Embedder == nil || r.Store == nil {
		return nil, fmt.Errorf("%w: retriever embedder and store are required", errs.ErrInvalidArgument)
	}
	if err := r.Budget.Validate(); err != nil {
		return nil, err
	}
	if opts.TopK < 0 {
		return nil, fmt.Errorf("%w: retrieve top-k must be non-negative", errs.ErrInvalidArgument)
	}
	topK := opts.TopK
	if topK == 0 {
		topK = DefaultTopK
	}
	if r.Budget.MaxTopK > 0 && topK > r.Budget.MaxTopK {
		return nil, fmt.Errorf("%w: retrieve top-k %d exceeds budget %d", errs.ErrResourceExhausted, topK, r.Budget.MaxTopK)
	}
	meta := r.Embedder.Metadata()
	if err := meta.Validate(); err != nil {
		return nil, err
	}
	if err := checkStoreCompatibility(r.Store, meta); err != nil {
		return nil, err
	}
	filters, tenant, tenantScoped, err := retrieveTenantScope(ctx, opts.Filters)
	if err != nil {
		return nil, err
	}

	runCtx := ctx
	if r.Budget.MaxElapsed > 0 {
		var cancel context.CancelFunc
		runCtx, cancel = context.WithTimeout(ctx, r.Budget.MaxElapsed)
		defer cancel()
	}
	if r.Tracer != nil {
		var span *observability.Span
		runCtx, span = r.Tracer.Start(runCtx, observability.StageRetrieval)
		defer func() { span.End(err) }()
	}
	vectors, err := r.Embedder.Embed(runCtx, []string{query})
	if err != nil {
		return nil, err
	}
	if len(vectors) != 1 {
		return nil, fmt.Errorf("%w: embedder returned %d vectors for 1 query", errs.ErrInvalidState, len(vectors))
	}
	if err := validateVector(vectors[0], meta.Dimension, meta.Metric); err != nil {
		return nil, err
	}
	hits, err = r.Store.Search(runCtx, vectors[0], SearchOptions{
		TopK:       topK,
		Filters:    filters,
		MaxScanned: r.Budget.MaxScanned,
	})
	if err != nil {
		return nil, err
	}
	// Filter tenant mendahului reranker: konten tenant lain tidak boleh
	// pernah masuk ke reranker (model pihak ketiga dapat membocorkan
	// keberadaan/teks lewat skor/urutan) dan tidak membuang slot topK.
	if tenantScoped {
		hits = filterHitsByTenant(hits, tenant)
	}
	if opts.Rerank && r.Reranker != nil {
		reranked, err := r.Reranker.Rerank(runCtx, query, hits)
		if err != nil {
			return nil, err
		}
		hits = reranked
		if len(hits) > topK {
			hits = hits[:topK]
		}
	}
	return hits, nil
}

// TextRecord adalah satu teks yang akan di-embed dan diindeks.
type TextRecord struct {
	ID       string
	Text     string
	Metadata map[string]string
}

// IndexTexts meng-embed satu batch teks sekaligus dan meng-upsert hasilnya
// ke store. Batch tidak transaksional: bila upsert di tengah gagal, record
// yang sudah terindeks tetap tersimpan dan jumlahnya dikembalikan bersama
// error. ID duplikat dalam satu batch ditolak sebelum embedding.
func IndexTexts(ctx context.Context, embedder Embedder, store VectorStore, records []TextRecord) (int, error) {
	if ctx == nil {
		return 0, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if embedder == nil || store == nil {
		return 0, fmt.Errorf("%w: embedder and store are required", errs.ErrInvalidArgument)
	}
	meta := embedder.Metadata()
	if err := meta.Validate(); err != nil {
		return 0, err
	}
	if err := checkStoreCompatibility(store, meta); err != nil {
		return 0, err
	}
	seen := make(map[string]struct{}, len(records))
	texts := make([]string, len(records))
	for i, rec := range records {
		if strings.TrimSpace(rec.ID) == "" {
			return 0, fmt.Errorf("%w: text record id is required", errs.ErrInvalidArgument)
		}
		if _, dup := seen[rec.ID]; dup {
			return 0, fmt.Errorf("%w: duplicate text record id %q", errs.ErrInvalidArgument, rec.ID)
		}
		seen[rec.ID] = struct{}{}
		texts[i] = rec.Text
	}
	vectors, err := embedder.Embed(ctx, texts)
	if err != nil {
		return 0, err
	}
	if len(vectors) != len(records) {
		return 0, fmt.Errorf("%w: embedder returned %d vectors for %d texts", errs.ErrInvalidState, len(vectors), len(records))
	}
	indexed := 0
	for i, rec := range records {
		if err := validateVector(vectors[i], meta.Dimension, meta.Metric); err != nil {
			return indexed, fmt.Errorf("record %q: %w", rec.ID, err)
		}
		if err := store.Upsert(ctx, VectorRecord{ID: rec.ID, Vector: vectors[i], Metadata: cloneMetadata(rec.Metadata)}); err != nil {
			return indexed, err
		}
		indexed++
	}
	return indexed, nil
}
