// Package rag menyediakan kontrak embedding, vector store exact-search
// referensi Pure Go, dan retrieval terfilter dengan budget eksplisit.
//
// Paket ini adalah sisi retrieval dari RAG: ia tidak mengimpor dokumen
// (ingestion adalah T16.4), tidak menjalankan model, dan tidak memiliki
// jaringan keluar. Embedding lokal lewat model TASK_14 masuk melalui
// antarmuka Embedder; provider remote adalah adapter aplikasi di belakang
// antarmuka yang sama, bukan dependensi inti.
package rag

import (
	"context"
	"fmt"
	"hash/fnv"
	"math"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// Metric adalah metrik kemiripan yang dipakai index dan embedding.
type Metric string

const (
	MetricCosine Metric = "cosine"
	MetricDot    Metric = "dot"
)

// Validate memeriksa metrik termasuk himpunan tertutup.
func (m Metric) Validate() error {
	switch m {
	case MetricCosine, MetricDot:
		return nil
	default:
		return fmt.Errorf("%w: unknown similarity metric %q", errs.ErrInvalidArgument, m)
	}
}

// EmbeddingMetadata mendeskripsikan satu model embedding: identitas,
// versi, dimensi vektor, dan metrik. Metadata yang kompatibel dengan
// index adalah syarat sebelum search apa pun dilakukan.
type EmbeddingMetadata struct {
	Model     string
	Version   string
	Dimension int
	Metric    Metric
}

// Validate memeriksa metadata embedding.
func (m EmbeddingMetadata) Validate() error {
	if strings.TrimSpace(m.Model) == "" {
		return fmt.Errorf("%w: embedding model is required", errs.ErrInvalidArgument)
	}
	if strings.TrimSpace(m.Version) == "" {
		return fmt.Errorf("%w: embedding version is required", errs.ErrInvalidArgument)
	}
	if m.Dimension <= 0 {
		return fmt.Errorf("%w: embedding dimension must be positive", errs.ErrInvalidArgument)
	}
	if err := m.Metric.Validate(); err != nil {
		return err
	}
	return nil
}

// Embedder menghasilkan vektor embedding untuk teks. Implementasi wajib
// menghormati ctx dan mengembalikan tepat satu vektor per teks input
// dengan dimensi sesuai Metadata.
type Embedder interface {
	Embed(ctx context.Context, texts []string) ([][]float32, error)
	Metadata() EmbeddingMetadata
}

// FuncEmbedder menyesuaikan fungsi biasa menjadi Embedder. Transformasi
// ini adalah titik adapter untuk model lokal TASK_14 maupun provider
// remote milik aplikasi, tanpa membuat keduanya dependensi inti paket ini.
type FuncEmbedder struct {
	Meta EmbeddingMetadata
	Fn   func(ctx context.Context, texts []string) ([][]float32, error)
}

// Embed menjalankan fungsi yang dibungkus setelah validasi metadata.
func (e *FuncEmbedder) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	if e == nil || e.Fn == nil {
		return nil, fmt.Errorf("%w: embedding function is nil", errs.ErrInvalidArgument)
	}
	if ctx == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := e.Meta.Validate(); err != nil {
		return nil, err
	}
	return e.Fn(ctx, texts)
}

// Metadata mengembalikan metadata embedder.
func (e *FuncEmbedder) Metadata() EmbeddingMetadata {
	if e == nil {
		return EmbeddingMetadata{}
	}
	return e.Meta
}

// HashEmbedder adalah embedder referensi deterministik untuk test dan
// fixture: vektor dihasilkan dari hash teks. Ia **bukan** embedding
// semantik dan tidak boleh dipakai untuk kualitas retrieval produksi.
type HashEmbedder struct {
	meta EmbeddingMetadata
}

// NewHashEmbedder membuat HashEmbedder dengan dimensi dan metrik tertentu.
func NewHashEmbedder(dimension int, metric Metric) (*HashEmbedder, error) {
	meta := EmbeddingMetadata{Model: "hash-reference", Version: "1", Dimension: dimension, Metric: metric}
	if err := meta.Validate(); err != nil {
		return nil, err
	}
	return &HashEmbedder{meta: meta}, nil
}

// Metadata mengembalikan metadata hash embedder.
func (e *HashEmbedder) Metadata() EmbeddingMetadata { return e.meta }

// Embed menghasilkan vektor deterministik per teks.
func (e *HashEmbedder) Embed(ctx context.Context, texts []string) ([][]float32, error) {
	if ctx == nil {
		return nil, errs.ErrInvalidArgument
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	out := make([][]float32, len(texts))
	for i, text := range texts {
		out[i] = hashVector(text, e.meta.Dimension)
	}
	return out, nil
}

func hashVector(text string, dimension int) []float32 {
	hasher := fnv.New64a()
	_, _ = hasher.Write([]byte(text))
	state := hasher.Sum64()
	if state == 0 {
		state = 0x9E3779B97F4A7C15
	}
	out := make([]float32, dimension)
	for i := range out {
		// xorshift64* — deterministik lintas platform untuk seed yang sama.
		state ^= state >> 12
		state ^= state << 25
		state ^= state >> 27
		mixed := state * 0x2545F4914F6CDD1D
		unit := float64(mixed>>11) / float64(1<<53) // [0,1)
		out[i] = float32(unit*2 - 1)
	}
	return out
}

// validateVector memeriksa satu vektor terhadap dimensi dan metrik:
// panjang harus cocok, semua nilai finite, dan untuk cosine vektor tidak
// boleh nol.
func validateVector(vec []float32, dimension int, metric Metric) error {
	if len(vec) != dimension {
		return fmt.Errorf("%w: vector dimension %d, want %d", errs.ErrInvalidArgument, len(vec), dimension)
	}
	norm := 0.0
	for _, value := range vec {
		f := float64(value)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return fmt.Errorf("%w: vector contains non-finite value", errs.ErrInvalidArgument)
		}
		norm += f * f
	}
	if metric == MetricCosine && norm == 0 {
		return fmt.Errorf("%w: cosine vector must be non-zero", errs.ErrInvalidArgument)
	}
	return nil
}

func dotProduct(a, b []float32) float64 {
	var total float64
	for i := range a {
		total += float64(a[i]) * float64(b[i])
	}
	return total
}

func vectorNorm(vec []float32) float64 {
	return math.Sqrt(dotProduct(vec, vec))
}
