package inference

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/errs"
)

// InferFunc menghubungkan RequestScheduler (admission, fairness,
// grouping batch, kuota) ke eksekusi generation nyata (T30.3). Input
// yang tidak cocok tipenya ditolak eksplisit; tidak ada fallback diam-diam.

// InferFunc mengembalikan InferFunc untuk RequestScheduler yang
// menjalankan prompt token IDs (input []int64) lewat GenerateIDs.
// Hasilnya *TextResult. Aman untuk eksekusi bersamaan dari banyak
// goroutine generation berbeda pada generator yang sama (state per
// stream terpisah), kecuali ForwardFn manual yang terdokumentasi lain.
func (g *GGUFGenerator) InferFunc() InferFunc {
	return func(ctx context.Context, input any) (any, error) {
		if g == nil {
			return nil, fmt.Errorf("%w: nil GGUF generator", errs.ErrInvalidArgument)
		}
		ids, ok := input.([]int64)
		if !ok {
			return nil, fmt.Errorf("%w: GGUF scheduled input must be []int64 prompt token IDs, got %T", errs.ErrInvalidArgument, input)
		}
		return g.GenerateIDs(ctx, ids)
	}
}

// InferFunc mengembalikan InferFunc untuk RequestScheduler yang
// menjalankan TextRequest lewat Generate. Perhatian: TextGenerator
// menserialisasi panggilan generation internalnya dengan mutex, sehingga
// anggota batch yang dieksekusi bersamaan oleh scheduler tetap berjalan
// sekuensial di dalam generator ini (fallback sekuensial yang eksplisit
// untuk jalur bundle; jalur GGUF tidak menserialisasi).
func (g *TextGenerator) InferFunc() InferFunc {
	return func(ctx context.Context, input any) (any, error) {
		if g == nil {
			return nil, fmt.Errorf("%w: nil text generator", errs.ErrInvalidArgument)
		}
		req, ok := input.(TextRequest)
		if !ok {
			return nil, fmt.Errorf("%w: text scheduled input must be TextRequest, got %T", errs.ErrInvalidArgument, input)
		}
		return g.Generate(ctx, req)
	}
}
