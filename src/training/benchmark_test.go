package training

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/adhitiad/gotorch/src/data"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
)

// Loader benchmark meniru fixture test resep (mlpTestConfig dan
// transformerTestConfig) tetapi menerima *testing.B.

func benchMLPLoader(b *testing.B) (*data.DataLoader, *data.RandomSampler) {
	b.Helper()
	samples := make([]data.Sample, 0, 8)
	for x := 1; x <= 8; x++ {
		sample, err := data.NewSample(map[string]any{
			"x": []float64{float64(x)},
			"y": []float64{2*float64(x) + 1},
		})
		if err != nil {
			b.Fatalf("NewSample: %v", err)
		}
		samples = append(samples, sample)
	}
	dataset := &recipeSliceDataset{samples: samples}
	b.Cleanup(func() { _ = dataset.Close() })

	sampler, err := data.NewRandomSampler(8, 7)
	if err != nil {
		b.Fatalf("NewRandomSampler: %v", err)
	}
	batcher, err := data.NewBatcher(4, data.KeepLast, data.DefaultCollate)
	if err != nil {
		b.Fatalf("NewBatcher: %v", err)
	}
	loader, err := data.NewDataLoader(batcher, dataset, sampler, 1, 0)
	if err != nil {
		b.Fatalf("NewDataLoader: %v", err)
	}
	return loader, sampler
}

func benchTransformerLoader(b *testing.B) (*data.DataLoader, *data.RandomSampler) {
	b.Helper()
	sequences := [][]int64{
		{1, 2, 3, 4},
		{2, 3, 4, 5},
		{3, 4, 5, 6},
		{1, 3, 5, 2},
		{2, 4, 6, 1},
		{6, 5, 4, 3},
	}
	samples := make([]data.Sample, 0, len(sequences))
	for _, seq := range sequences {
		sample, err := data.NewSample(map[string]any{
			"input_ids":  append([]int64(nil), seq[:3]...),
			"target_ids": append([]int64(nil), seq[3:]...),
		})
		if err != nil {
			b.Fatalf("NewSample: %v", err)
		}
		samples = append(samples, sample)
	}
	dataset := &recipeSliceDataset{samples: samples}
	b.Cleanup(func() { _ = dataset.Close() })

	sampler, err := data.NewRandomSampler(int64(len(samples)), 7)
	if err != nil {
		b.Fatalf("NewRandomSampler: %v", err)
	}
	batcher, err := data.NewBatcher(2, data.KeepLast, data.DefaultCollate)
	if err != nil {
		b.Fatalf("NewBatcher: %v", err)
	}
	loader, err := data.NewDataLoader(batcher, dataset, sampler, 1, 0)
	if err != nil {
		b.Fatalf("NewDataLoader: %v", err)
	}
	return loader, sampler
}

func reportThroughput(b *testing.B, samplesPerOp, tokensPerOp float64) {
	b.Helper()
	elapsed := b.Elapsed().Seconds()
	if elapsed <= 0 {
		return
	}
	b.ReportMetric(samplesPerOp*float64(b.N)/elapsed, "samples/s")
	if tokensPerOp > 0 {
		b.ReportMetric(tokensPerOp*float64(b.N)/elapsed, "tokens/s")
	}
}

// BenchmarkMLPRecipeTrain mengukur throughput end-to-end resep MLP
// (koleksi data dari loader + train) dalam sampel per detik.
func BenchmarkMLPRecipeTrain(b *testing.B) {
	loader, sampler := benchMLPLoader(b)
	cfg := mlpTestConfig(2, 7)
	recipe, err := NewMLPRegressor(cfg, 1, 8, loader, sampler, nil)
	if err != nil {
		b.Fatalf("NewMLPRegressor: %v", err)
	}
	b.Cleanup(func() { _ = recipe.Close() })

	ctx := context.Background()
	const samplesPerEpoch = 8.0
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := recipe.Train(ctx); err != nil {
			b.Fatalf("Train iterasi %d: %v", i, err)
		}
	}
	reportThroughput(b, samplesPerEpoch*float64(cfg.Epochs), 0)
}

// BenchmarkTransformerRecipeTrainEndToEnd mengukur throughput end-to-end
// resep transformer: koleksi sampel SFT dari loader termasuk di dalam
// waktu yang diukur (data wait + compute).
func BenchmarkTransformerRecipeTrainEndToEnd(b *testing.B) {
	loader, sampler := benchTransformerLoader(b)
	cfg, modelCfg := transformerTestConfig(1, 7)
	cfg.Optimizer = "sgd"
	cfg.LearningRate = 0.005
	recipe, err := NewTransformerRecipe(cfg, modelCfg, loader, sampler, nil)
	if err != nil {
		b.Fatalf("NewTransformerRecipe: %v", err)
	}
	b.Cleanup(func() { _ = recipe.Close() })

	ctx := context.Background()
	// Fixture: 6 sampel, masing-masing 3 token input + 1 token target.
	const samplesPerOp = 6.0
	const tokensPerOp = 24.0
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := recipe.Train(ctx); err != nil {
			b.Fatalf("Train iterasi %d: %v", i, err)
		}
	}
	reportThroughput(b, samplesPerOp, tokensPerOp)
}

// BenchmarkTransformerRecipeTrainComputeOnly mengukur waktu compute murni
// trainer: sampel dikumpulkan sekali sebelum timer jalan, lalu loop hanya
// memanggil SFTTrainer.Train. Selisih terhadap benchmark end-to-end adalah
// pendekatan data wait (koleksi loader) pada fixture yang sama.
func BenchmarkTransformerRecipeTrainComputeOnly(b *testing.B) {
	loader, sampler := benchTransformerLoader(b)
	cfg, modelCfg := transformerTestConfig(1, 7)
	cfg.Optimizer = "sgd"
	cfg.LearningRate = 0.005
	recipe, err := NewTransformerRecipe(cfg, modelCfg, loader, sampler, nil)
	if err != nil {
		b.Fatalf("NewTransformerRecipe: %v", err)
	}
	b.Cleanup(func() { _ = recipe.Close() })

	ctx := context.Background()
	if _, err := recipe.Train(ctx); err != nil {
		b.Fatalf("Train pemanasan: %v", err)
	}
	if recipe.trainer == nil {
		b.Fatal("trainer resep belum terbentuk setelah Train pemanasan")
	}
	samples, err := CollectSFTSamples(ctx, recipe.loader)
	if err != nil {
		b.Fatalf("CollectSFTSamples: %v", err)
	}
	const tokensPerOp = 24.0
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := recipe.trainer.Train(ctx, samples); err != nil {
			b.Fatalf("Train iterasi %d: %v", i, err)
		}
	}
	reportThroughput(b, float64(len(samples)), tokensPerOp)
}

// BenchmarkCollectSFTSamplesDataOnly mengukur waktu data murni: satu
// lintasan DataLoader sampai []SFTSample tanpa forward/backward apa pun.
// Bersama benchmark end-to-end dan compute-only, ini memisahkan data wait
// dari waktu compute model pada fixture yang sama.
func BenchmarkCollectSFTSamplesDataOnly(b *testing.B) {
	loader, _ := benchTransformerLoader(b)
	ctx := context.Background()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		samples, err := CollectSFTSamples(ctx, loader)
		if err != nil {
			b.Fatalf("CollectSFTSamples iterasi %d: %v", i, err)
		}
		if len(samples) != 6 {
			b.Fatalf("jumlah sampel iterasi %d = %d, want 6", i, len(samples))
		}
	}
	reportThroughput(b, 6, 24)
}

func benchCheckpointFixture(b *testing.B) (*Checkpoint, string, int64) {
	b.Helper()
	linear, err := nn.NewLinear("bench_big", nn.LinearConfig{
		In:    1000,
		Out:   100,
		DType: dtype.Float32,
		Bias:  true,
	})
	if err != nil {
		b.Fatalf("NewLinear: %v", err)
	}
	b.Cleanup(func() { _ = linear.Close() })
	state, err := nn.StateDictOf(linear)
	if err != nil {
		b.Fatalf("StateDictOf: %v", err)
	}
	b.Cleanup(func() { _ = state.Close() })
	checkpoint := NewCheckpoint(1, 10, 0.01, 42, state)
	path := filepath.Join(b.TempDir(), "checkpoint.bin")
	if err := checkpoint.Save(path); err != nil {
		b.Fatalf("Save awal: %v", err)
	}
	info, err := os.Stat(path)
	if err != nil {
		b.Fatalf("Stat checkpoint: %v", err)
	}
	return checkpoint, path, info.Size()
}

// BenchmarkTrainingCheckpointSave mengukur waktu simpan checkpoint v3
// atomik (marshal + tulis temp + sync + rename) untuk model 100.100
// parameter float32.
func BenchmarkTrainingCheckpointSave(b *testing.B) {
	checkpoint, path, size := benchCheckpointFixture(b)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := checkpoint.Save(path); err != nil {
			b.Fatalf("Save iterasi %d: %v", i, err)
		}
	}
	if elapsed := b.Elapsed().Seconds(); elapsed > 0 {
		b.ReportMetric(float64(size)*float64(b.N)/elapsed/1048576, "MiB/s")
	}
}

// BenchmarkTrainingCheckpointLoadRestore mengukur waktu pemulihan:
// baca+validasi file, verifikasi checksum, parse, lalu terapkan state ke
// modul (nn.LoadStateDict dua fase).
func BenchmarkTrainingCheckpointLoadRestore(b *testing.B) {
	_, path, size := benchCheckpointFixture(b)
	linear, err := nn.NewLinear("bench_big", nn.LinearConfig{
		In:    1000,
		Out:   100,
		DType: dtype.Float32,
		Bias:  true,
	})
	if err != nil {
		b.Fatalf("NewLinear target: %v", err)
	}
	b.Cleanup(func() { _ = linear.Close() })

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		loaded, err := Load(path)
		if err != nil {
			b.Fatalf("Load iterasi %d: %v", i, err)
		}
		if err := nn.LoadStateDict(linear, loaded.Model); err != nil {
			b.Fatalf("LoadStateDict iterasi %d: %v", i, err)
		}
		_ = loaded.Model.Close()
	}
	if elapsed := b.Elapsed().Seconds(); elapsed > 0 {
		b.ReportMetric(float64(size)*float64(b.N)/elapsed/1048576, "MiB/s")
	}
}
