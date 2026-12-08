package rag

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"
	"sync"

	"github.com/adhitiad/gotorch/src/errs"
)

// ErrVectorNotFound dikembalikan Delete/Get atas ID yang tidak ada.
var ErrVectorNotFound = errors.New("gotorch: vector record not found")

// DefaultTopK adalah jumlah hasil default bila SearchOptions.TopK nol.
const DefaultTopK = 10

// VectorRecord adalah satu vektor tersimpan beserta metadata filternya.
// Metadata adalah string equality-match; kunci dengan nilai kosong tetap
// merupakan filter yang sah.
type VectorRecord struct {
	ID       string
	Vector   []float32
	Metadata map[string]string
}

// SearchOptions mengontrol satu pencarian exact.
type SearchOptions struct {
	// TopK adalah jumlah hasil maksimum. Nol berarti DefaultTopK.
	TopK int
	// Filters menuntut semua pasangan kunci=nilai cocok pada record.
	Filters map[string]string
	// MaxScanned membatasi jumlah record yang cocok dengan filter sebelum
	// scoring. Nol berarti tanpa batas. Nilai terlampaui menghasilkan
	// ErrResourceExhausted, bukan hasil parsial diam-diam.
	MaxScanned int64
}

// SearchHit adalah satu hasil pencarian beserta skor metriknya.
type SearchHit struct {
	ID       string
	Score    float64
	Metadata map[string]string
}

// VectorStore adalah kontrak penyimpanan vektor untuk adapter saat ini
// (exact index) maupun adapter masa depan di belakang capability yang
// sama. Implementasi wajib menghormati ctx dan menghasilkan urutan hasil
// yang deterministik untuk input yang sama.
type VectorStore interface {
	Upsert(ctx context.Context, rec VectorRecord) error
	Delete(ctx context.Context, id string) error
	Search(ctx context.Context, query []float32, opts SearchOptions) ([]SearchHit, error)
	Len() int
}

// ExactIndex adalah vector store referensi exact-search Pure Go:
// cosine/dot murni atas semua record yang lolos filter, urutan hasil
// deterministik (skor menurun, lalu ID menaik sebagai tie-break).
type ExactIndex struct {
	mu        sync.RWMutex
	dimension int
	metric    Metric
	records   map[string]VectorRecord
}

// NewExactIndex membuat index exact dengan dimensi dan metrik tetap.
// Dimensi atau metrik yang berbeda pada setiap record/query ditolak.
func NewExactIndex(dimension int, metric Metric) (*ExactIndex, error) {
	if dimension <= 0 {
		return nil, fmt.Errorf("%w: vector dimension must be positive", errs.ErrInvalidArgument)
	}
	if err := metric.Validate(); err != nil {
		return nil, err
	}
	return &ExactIndex{dimension: dimension, metric: metric, records: map[string]VectorRecord{}}, nil
}

// Dimension mengembalikan dimensi vektor index ini.
func (idx *ExactIndex) Dimension() int { return idx.dimension }

// Metric mengembalikan metrik index ini.
func (idx *ExactIndex) Metric() Metric { return idx.metric }

// Len mengembalikan jumlah record tersimpan.
func (idx *ExactIndex) Len() int {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	return len(idx.records)
}

// Upsert menyimpan record baru atau mengganti record dengan ID sama.
func (idx *ExactIndex) Upsert(ctx context.Context, rec VectorRecord) error {
	if ctx == nil {
		return errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if strings.TrimSpace(rec.ID) == "" {
		return fmt.Errorf("%w: vector record id is required", errs.ErrInvalidArgument)
	}
	if err := validateVector(rec.Vector, idx.dimension, idx.metric); err != nil {
		return err
	}
	stored := VectorRecord{
		ID:       rec.ID,
		Vector:   append([]float32(nil), rec.Vector...),
		Metadata: cloneMetadata(rec.Metadata),
	}
	idx.mu.Lock()
	defer idx.mu.Unlock()
	idx.records[rec.ID] = stored
	return nil
}

// Delete menghapus record berdasarkan ID.
func (idx *ExactIndex) Delete(ctx context.Context, id string) error {
	if ctx == nil {
		return errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	idx.mu.Lock()
	defer idx.mu.Unlock()
	if _, ok := idx.records[id]; !ok {
		return fmt.Errorf("%w: %q", ErrVectorNotFound, id)
	}
	delete(idx.records, id)
	return nil
}

// Search menghitung skor exact atas record yang lolos filter dan
// mengembalikan hingga TopK hasil dalam urutan deterministik.
func (idx *ExactIndex) Search(ctx context.Context, query []float32, opts SearchOptions) ([]SearchHit, error) {
	if ctx == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := validateVector(query, idx.dimension, idx.metric); err != nil {
		return nil, err
	}
	if opts.TopK < 0 {
		return nil, fmt.Errorf("%w: search top-k must be non-negative", errs.ErrInvalidArgument)
	}
	if opts.MaxScanned < 0 {
		return nil, fmt.Errorf("%w: search max scanned must be non-negative", errs.ErrInvalidArgument)
	}
	for key := range opts.Filters {
		if strings.TrimSpace(key) == "" {
			return nil, fmt.Errorf("%w: search filter key must be non-empty", errs.ErrInvalidArgument)
		}
	}
	topK := opts.TopK
	if topK == 0 {
		topK = DefaultTopK
	}

	idx.mu.RLock()
	defer idx.mu.RUnlock()
	hits := make([]SearchHit, 0, len(idx.records))
	queryNorm := 0.0
	if idx.metric == MetricCosine {
		queryNorm = vectorNorm(query)
	}
	for _, rec := range idx.records {
		if !matchesFilters(rec.Metadata, opts.Filters) {
			continue
		}
		hits = append(hits, SearchHit{ID: rec.ID, Metadata: cloneMetadata(rec.Metadata)})
	}
	if opts.MaxScanned > 0 && int64(len(hits)) > opts.MaxScanned {
		return nil, fmt.Errorf("%w: retrieval scan budget %d exceeded by %d candidates", errs.ErrResourceExhausted, opts.MaxScanned, len(hits))
	}
	for i := range hits {
		rec := idx.records[hits[i].ID]
		dot := dotProduct(query, rec.Vector)
		if idx.metric == MetricCosine {
			recNorm := vectorNorm(rec.Vector)
			hits[i].Score = dot / (queryNorm * recNorm)
		} else {
			hits[i].Score = dot
		}
		if math.IsNaN(hits[i].Score) || math.IsInf(hits[i].Score, 0) {
			return nil, fmt.Errorf("%w: non-finite similarity score for %q", errs.ErrInvalidState, hits[i].ID)
		}
	}
	sort.Slice(hits, func(i, j int) bool {
		if hits[i].Score != hits[j].Score {
			return hits[i].Score > hits[j].Score
		}
		return hits[i].ID < hits[j].ID
	})
	if len(hits) > topK {
		hits = hits[:topK]
	}
	if hits == nil {
		hits = []SearchHit{}
	}
	return hits, nil
}

func matchesFilters(metadata, filters map[string]string) bool {
	for key, want := range filters {
		if metadata[key] != want {
			return false
		}
	}
	return true
}

func cloneMetadata(metadata map[string]string) map[string]string {
	if metadata == nil {
		return nil
	}
	out := make(map[string]string, len(metadata))
	for k, v := range metadata {
		out[k] = v
	}
	return out
}

var _ VectorStore = (*ExactIndex)(nil)
