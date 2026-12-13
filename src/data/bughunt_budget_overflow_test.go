package data

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

// Regresi D5-3: akumulasi anggaran batch tidak boleh overflow
// int64 melewati batas (total wrap negatif lolos perbandingan).
func TestDataLoaderBatchBudgetOverflowRejected(t *testing.T) {
	// Estimator dipanggil bersamaan dari goroutine worker loader, jadi
	// ia harus aman konkurensi dan tidak bergantung urutan panggilan:
	// nilai diturunkan murni dari identitas sampel (field "id").
	estimator := func(sample Sample) (int64, error) {
		id, _ := sample.Value("id")
		if id == int64(0) {
			return 60, nil
		}
		return math.MaxInt64, nil
	}
	dataset := &countingDataset{length: 4}
	sampler := fixedSampler{indices: []int64{0, 1, 2, 3}}
	loader, err := NewDataLoaderWithOptions(testBatcher(t, 2), dataset, sampler, 2, 1, LoaderOptions{
		MaxBatchBytes:       100,
		EstimateSampleBytes: estimator,
	})
	if err != nil {
		t.Fatal(err)
	}
	iterator, err := loader.Iterate(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	defer iterator.Close()
	batch, err := iterator.Next(context.Background())
	if batch != nil || !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("Next = %v, %v; want batch nil + ErrInvalidArgument (budget overflow diterima)", batch, err)
	}
}
