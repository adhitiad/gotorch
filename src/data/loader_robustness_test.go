package data

import (
	"context"
	"errors"
	"io"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// delayDataset menunda pembacaan indeks tertentu (mengabaikan ctx selama
// tidur) untuk menguji urutan penyelesaian worker.
type delayDataset struct {
	length int64
	delays map[int64]time.Duration
	active atomic.Int64
}

func (d *delayDataset) Len() int64 { return d.length }

func (d *delayDataset) At(ctx context.Context, index int64) (Sample, error) {
	if err := checkContext(ctx); err != nil {
		return Sample{}, err
	}
	d.active.Add(1)
	defer d.active.Add(-1)
	if delay := d.delays[index]; delay > 0 {
		time.Sleep(delay)
	}
	return NewSample(map[string]any{"id": index})
}

func (d *delayDataset) Close() error { return nil }

// panicDataset panik pada indeks tertentu untuk menguji isolasi panic worker.
type panicDataset struct {
	length     int64
	panicIndex int64
}

func (d *panicDataset) Len() int64 { return d.length }

func (d *panicDataset) At(ctx context.Context, index int64) (Sample, error) {
	if err := checkContext(ctx); err != nil {
		return Sample{}, err
	}
	if index == d.panicIndex {
		panic("boom-42")
	}
	return NewSample(map[string]any{"id": index})
}

func (d *panicDataset) Close() error { return nil }

// slowDataset tidur tanpa menghormati ctx selama At untuk menguji
// cancellation dan Close terhadap source yang lambat.
type slowDataset struct {
	length int64
	delay  time.Duration
	active atomic.Int64
}

func (d *slowDataset) Len() int64 { return d.length }

func (d *slowDataset) At(ctx context.Context, index int64) (Sample, error) {
	if err := checkContext(ctx); err != nil {
		return Sample{}, err
	}
	d.active.Add(1)
	defer d.active.Add(-1)
	time.Sleep(d.delay)
	return NewSample(map[string]any{"id": index})
}

func (d *slowDataset) Close() error { return nil }

func TestDataLoaderOptionsValidation(t *testing.T) {
	batcher := testBatcher(t, 2)
	dataset := &countingDataset{length: 4}
	sampler := fixedSampler{indices: []int64{0, 1, 2, 3}}
	estimator := func(Sample) (int64, error) { return 1, nil }

	cases := []struct {
		name string
		opts LoaderOptions
		ok   bool
	}{
		{name: "zero options", opts: LoaderOptions{}, ok: true},
		{name: "unordered", opts: LoaderOptions{Ordering: OrderingUnordered}, ok: true},
		{name: "unknown ordering", opts: LoaderOptions{Ordering: OrderingMode("random")}, ok: false},
		{name: "negative budget", opts: LoaderOptions{MaxBatchBytes: -1, EstimateSampleBytes: estimator}, ok: false},
		{name: "budget without estimator", opts: LoaderOptions{MaxBatchBytes: 100}, ok: false},
		{name: "budget with estimator", opts: LoaderOptions{MaxBatchBytes: 100, EstimateSampleBytes: estimator}, ok: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			loader, err := NewDataLoaderWithOptions(batcher, dataset, sampler, 1, 1, tc.opts)
			if tc.ok && err != nil {
				t.Fatalf("NewDataLoaderWithOptions: %v", err)
			}
			if !tc.ok && (loader != nil || !errors.Is(err, errs.ErrInvalidArgument)) {
				t.Fatalf("NewDataLoaderWithOptions = %v, %v", loader, err)
			}
		})
	}

	loader, err := NewDataLoader(batcher, dataset, sampler, 1, 1)
	if err != nil {
		t.Fatalf("NewDataLoader: %v", err)
	}
	if loader.Ordering() != OrderingDeterministic {
		t.Fatalf("ordering default = %q, want %q", loader.Ordering(), OrderingDeterministic)
	}
	var nilLoader *DataLoader
	if nilLoader.Ordering() != "" {
		t.Fatalf("ordering loader nil = %q, want kosong", nilLoader.Ordering())
	}
}

func TestDataLoaderUnorderedMode(t *testing.T) {
	mkLoader := func(t *testing.T, ordering OrderingMode) (*BatchIterator, *delayDataset) {
		t.Helper()
		dataset := &delayDataset{length: 6, delays: map[int64]time.Duration{0: 300 * time.Millisecond}}
		sampler := fixedSampler{indices: []int64{0, 1, 2, 3, 4, 5}}
		loader, err := NewDataLoaderWithOptions(testBatcher(t, 1), dataset, sampler, 4, 4, LoaderOptions{Ordering: ordering})
		if err != nil {
			t.Fatalf("NewDataLoaderWithOptions: %v", err)
		}
		iterator, err := loader.Iterate(context.Background())
		if err != nil {
			t.Fatalf("Iterate: %v", err)
		}
		return iterator, dataset
	}

	// Deterministik: batch 0 tetap pertama meski selesai terakhir.
	iterator, _ := mkLoader(t, OrderingDeterministic)
	first, err := iterator.Next(context.Background())
	if err != nil {
		t.Fatalf("Next deterministik: %v", err)
	}
	if got := first.Indices()[0]; got != 0 {
		t.Fatalf("batch deterministik pertama = %d, want 0", got)
	}
	if err := iterator.Close(); err != nil {
		t.Fatalf("Close deterministik: %v", err)
	}

	// Unordered: batch yang selesai duluan tiba duluan; himpunan tetap lengkap.
	iterator, dataset := mkLoader(t, OrderingUnordered)
	first, err = iterator.Next(context.Background())
	if err != nil {
		t.Fatalf("Next unordered: %v", err)
	}
	if got := first.Indices()[0]; got == 0 {
		t.Fatalf("batch unordered pertama = 0, want batch yang selesai duluan (bukan 0)")
	}
	seen := map[int64]bool{first.Indices()[0]: true}
	for {
		batch, err := iterator.Next(context.Background())
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			t.Fatalf("Next unordered: %v", err)
		}
		seen[batch.Indices()[0]] = true
	}
	if len(seen) != 6 {
		t.Fatalf("unordered menghasilkan %d batch unik, want 6 lengkap: %v", len(seen), seen)
	}
	if err := iterator.Close(); err != nil {
		t.Fatalf("Close unordered: %v", err)
	}
	if got := dataset.active.Load(); got != 0 {
		t.Fatalf("worker aktif setelah Close = %d", got)
	}
}

func TestDataLoaderWorkerPanicIsolated(t *testing.T) {
	dataset := &panicDataset{length: 6, panicIndex: 2}
	sampler := fixedSampler{indices: []int64{0, 1, 2, 3, 4, 5}}
	loader, err := NewDataLoader(testBatcher(t, 1), dataset, sampler, 2, 2)
	if err != nil {
		t.Fatalf("NewDataLoader: %v", err)
	}
	iterator, err := loader.Iterate(context.Background())
	if err != nil {
		t.Fatalf("Iterate: %v", err)
	}
	defer iterator.Close()

	var failure error
	for attempt := 0; attempt < 8 && failure == nil; attempt++ {
		batch, err := iterator.Next(context.Background())
		if batch != nil {
			continue
		}
		failure = err
	}
	if !errors.Is(failure, errs.ErrInvalidState) {
		t.Fatalf("error panic = %v, want ErrInvalidState", failure)
	}
	if !strings.Contains(failure.Error(), "boom-42") {
		t.Fatalf("error panic = %q, want nilai panic dipertahankan untuk diagnosis", failure)
	}
	// Kelangsungan hidup proses test itu sendiri membuktikan panic terisolasi.
	if err := iterator.Close(); err != nil {
		t.Fatalf("Close setelah panic: %v", err)
	}
}

func TestDataLoaderBatchMemoryBudget(t *testing.T) {
	estimator := func(Sample) (int64, error) { return 100, nil }
	mkLoader := func(t *testing.T, budget int64, estimate func(Sample) (int64, error)) *BatchIterator {
		t.Helper()
		dataset := &countingDataset{length: 4}
		sampler := fixedSampler{indices: []int64{0, 1, 2, 3}}
		loader, err := NewDataLoaderWithOptions(testBatcher(t, 2), dataset, sampler, 2, 1, LoaderOptions{
			MaxBatchBytes:       budget,
			EstimateSampleBytes: estimate,
		})
		if err != nil {
			t.Fatalf("NewDataLoaderWithOptions: %v", err)
		}
		iterator, err := loader.Iterate(context.Background())
		if err != nil {
			t.Fatalf("Iterate: %v", err)
		}
		t.Cleanup(func() { _ = iterator.Close() })
		return iterator
	}

	t.Run("budget terlampaui", func(t *testing.T) {
		iterator := mkLoader(t, 150, estimator)
		batch, err := iterator.Next(context.Background())
		if batch != nil || !errors.Is(err, errs.ErrInvalidArgument) || !strings.Contains(err.Error(), "memory budget") {
			t.Fatalf("Next = %v, %v", batch, err)
		}
	})
	t.Run("budget tepat lulus", func(t *testing.T) {
		iterator := mkLoader(t, 200, estimator)
		batches := collectBatches(t, iterator)
		if len(batches) != 2 {
			t.Fatalf("jumlah batch = %d, want 2", len(batches))
		}
	})
	t.Run("error estimator diteruskan", func(t *testing.T) {
		sentinel := errors.New("cannot estimate")
		failing := func(Sample) (int64, error) { return 0, sentinel }
		iterator := mkLoader(t, 1000, failing)
		if _, err := iterator.Next(context.Background()); !errors.Is(err, sentinel) {
			t.Fatalf("Next error = %v, want membungkus error estimator", err)
		}
	})
	t.Run("estimasi negatif ditolak", func(t *testing.T) {
		negative := func(Sample) (int64, error) { return -1, nil }
		iterator := mkLoader(t, 1000, negative)
		if _, err := iterator.Next(context.Background()); !errors.Is(err, errs.ErrInvalidArgument) {
			t.Fatalf("Next error = %v, want ErrInvalidArgument", err)
		}
	})
}

func TestDataLoaderEarlyCloseSemantics(t *testing.T) {
	dataset := &countingDataset{length: 8}
	sampler := fixedSampler{indices: []int64{0, 1, 2, 3, 4, 5, 6, 7}}
	loader, err := NewDataLoader(testBatcher(t, 1), dataset, sampler, 2, 2)
	if err != nil {
		t.Fatalf("NewDataLoader: %v", err)
	}
	iterator, err := loader.Iterate(context.Background())
	if err != nil {
		t.Fatalf("Iterate: %v", err)
	}
	batch, err := iterator.Next(context.Background())
	if err != nil || batch == nil || batch.Indices()[0] != 0 {
		t.Fatalf("Next pertama = %v, %v", batch, err)
	}
	if err := iterator.Close(); err != nil {
		t.Fatalf("Close pertama: %v", err)
	}
	if err := iterator.Close(); err != nil {
		t.Fatalf("Close kedua harus idempoten: %v", err)
	}
	if _, err := iterator.Next(context.Background()); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("Next setelah Close bersih = %v, want ErrInvalidState", err)
	}
	if got := dataset.active.Load(); got != 0 {
		t.Fatalf("worker aktif setelah Close = %d", got)
	}
}

func TestDataLoaderSlowSourceCancellation(t *testing.T) {
	dataset := &slowDataset{length: 4, delay: 400 * time.Millisecond}
	sampler := fixedSampler{indices: []int64{0, 1, 2, 3}}
	loader, err := NewDataLoader(testBatcher(t, 1), dataset, sampler, 1, 0)
	if err != nil {
		t.Fatalf("NewDataLoader: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(50*time.Millisecond, cancel)
	iterator, err := loader.Iterate(ctx)
	if err != nil {
		t.Fatalf("Iterate: %v", err)
	}
	start := time.Now()
	batch, err := iterator.Next(context.Background())
	if batch != nil || !errors.Is(err, context.Canceled) {
		t.Fatalf("Next = %v, %v; want context.Canceled", batch, err)
	}
	if elapsed := time.Since(start); elapsed > 300*time.Millisecond {
		t.Fatalf("Next lambat merespons pembatalan: %v", elapsed)
	}
	closeStart := time.Now()
	if err := iterator.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if elapsed := time.Since(closeStart); elapsed > 3*time.Second {
		t.Fatalf("Close tidak kembali tepat waktu: %v", elapsed)
	}
	if got := dataset.active.Load(); got != 0 {
		t.Fatalf("worker lambat masih aktif setelah Close = %d", got)
	}
}

func TestDataLoaderConcurrentIterators(t *testing.T) {
	dataset := &countingDataset{length: 8}
	sampler := fixedSampler{indices: []int64{0, 1, 2, 3, 4, 5, 6, 7}}
	loader, err := NewDataLoader(testBatcher(t, 2), dataset, sampler, 2, 2)
	if err != nil {
		t.Fatalf("NewDataLoader: %v", err)
	}
	first, err := loader.Iterate(context.Background())
	if err != nil {
		t.Fatalf("Iterate pertama: %v", err)
	}
	defer first.Close()
	second, err := loader.Iterate(context.Background())
	if err != nil {
		t.Fatalf("Iterate kedua: %v", err)
	}
	defer second.Close()

	for batchIndex := int64(0); batchIndex < 4; batchIndex++ {
		want := []int64{batchIndex * 2, batchIndex*2 + 1}
		b1, err := first.Next(context.Background())
		if err != nil {
			t.Fatalf("Next iterator pertama batch %d: %v", batchIndex, err)
		}
		b2, err := second.Next(context.Background())
		if err != nil {
			t.Fatalf("Next iterator kedua batch %d: %v", batchIndex, err)
		}
		if !equalInt64(b1.Indices(), want) || !equalInt64(b2.Indices(), want) {
			t.Fatalf("batch %d: pertama=%v kedua=%v want=%v", batchIndex, b1.Indices(), b2.Indices(), want)
		}
	}
	if _, err := first.Next(context.Background()); !errors.Is(err, io.EOF) {
		t.Fatalf("Next iterator pertama setelah akhir = %v, want EOF", err)
	}
	if _, err := second.Next(context.Background()); !errors.Is(err, io.EOF) {
		t.Fatalf("Next iterator kedua setelah akhir = %v, want EOF", err)
	}
}
