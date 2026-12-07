package training

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"testing"
)

// errBenchTargetReached adalah sentinel penanda callback mencapai target
// loss; trainer membungkusnya sebagai error OnEpochEnd yang menghentikan
// run, sehingga waktu terukur adalah waktu-sampai-target yang sebenarnya.
var errBenchTargetReached = errors.New("bench target loss reached")

// benchTargetCallback menghentikan pelatihan pada akhir epok pertama yang
// loss epoknya mencapai target (semantik stop yang sama seperti callback
// pengguna lain: error dari OnEpochEnd menghentikan run). Loss dan epok
// penyeberangan dicatat persis dari argumen callback epok tersebut.
type benchTargetCallback struct {
	target  float64
	loss    float64
	epoch   int
	reached bool
}

func (c *benchTargetCallback) OnTrainStart(ctx context.Context, config *Config) error {
	return nil
}

func (c *benchTargetCallback) OnTrainEnd(ctx context.Context, result *TrainResult) error {
	return nil
}

func (c *benchTargetCallback) OnEpochStart(ctx context.Context, epoch int) error {
	return nil
}

func (c *benchTargetCallback) OnEpochEnd(ctx context.Context, result *EpochResult) error {
	c.loss = result.Loss
	c.epoch = result.Epoch
	if result.Loss <= c.target {
		c.reached = true
		return errBenchTargetReached
	}
	return nil
}

func (c *benchTargetCallback) OnBatchStart(ctx context.Context, epoch int, batchIndex int64) error {
	return nil
}

func (c *benchTargetCallback) OnBatchEnd(ctx context.Context, epoch int, batchIndex int64, loss float64, err error) error {
	return nil
}

// benchPeakHeapBytes menyampling runtime.ReadMemStats().HeapInuse selama
// benchmark dan melaporkannya sebagai metrik peak-heap-bytes. Nilainya
// adalah heap global proses (bukan per-operasi), mengandung noise dan
// overhead sampling, sehingga hanya dapat dibandingkan dalam konteks
// run/lingkungan yang sama dan bukan pengganti profiling heap per-operasi.
func benchPeakHeapBytes(b *testing.B) (sample func(), report func()) {
	b.Helper()
	var peak uint64
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	peak = ms.HeapInuse
	sample = func() {
		runtime.ReadMemStats(&ms)
		if ms.HeapInuse > peak {
			peak = ms.HeapInuse
		}
	}
	report = func() { b.ReportMetric(float64(peak), "peak-heap-bytes") }
	return sample, report
}

func benchMLPRecipeForTarget(b *testing.B, epochs int, cb Callback) *MLPRegressor {
	b.Helper()
	loader, sampler := benchMLPLoader(b)
	recipe, err := NewMLPRegressor(mlpTestConfig(epochs, 7), 1, 8, loader, sampler, cb)
	if err != nil {
		b.Fatal(err)
	}
	return recipe
}

func benchTransformerRecipeForTarget(b *testing.B, epochs int, cb Callback) *TransformerRecipe {
	b.Helper()
	loader, sampler := benchTransformerLoader(b)
	cfg, modelCfg := transformerTestConfig(epochs, 7)
	cfg.Optimizer = "sgd"
	cfg.LearningRate = 0.005
	recipe, err := NewTransformerRecipe(cfg, modelCfg, loader, sampler, cb)
	if err != nil {
		b.Fatal(err)
	}
	return recipe
}

// benchVerifyTargetFixture menjalankan satu pelatihan segar tak-tertimed
// sebagai gerbang mutu sebelum timing: dua resep segar dengan seed sama
// harus menghasilkan FinalLoss yang identik persis (fixture deterministik:
// inisialisasi, urutan sampler, optimizer, precision, dan data split sama),
// lalu satu resep berkali-target harus benar-benar mencapai target.
func benchVerifyTargetFixture(b *testing.B, buildDeterminism func() float64, buildTarget func(cb *benchTargetCallback), target float64) {
	b.Helper()
	first := buildDeterminism()
	second := buildDeterminism()
	if first != second {
		b.Fatalf("nondeterministic fixture: final losses %g != %g for identical seeds", first, second)
	}
	cb := &benchTargetCallback{target: target}
	buildTarget(cb)
	if !cb.reached {
		b.Fatalf("target %g not reached within epoch budget (last epoch %d loss %g)", target, cb.epoch, cb.loss)
	}
	if cb.loss > target {
		b.Fatalf("target callback loss %g exceeds target %g", cb.loss, target)
	}
}

// BenchmarkMLPTimeToTargetLoss mengukur waktu pelatihan sampai loss MSE
// rata-rata epok turun ke target, dari inisialisasi segar yang identik di
// setiap iterasi (resep dibangun ulang di luar timer). Target 400 dipilih
// dari lintasan terukur fixture ini (loss awal ≈590,0; epok ke-14 pertama
// kali ≤400 pada pilot T12.3): ini milestone konvergensi relatif-fixture,
// bukan klaim kualitas regresi absolut. Konfigurasi identik di semua
// iterasi: seed 7 (init bobot dan sampler), adam lr 0.01, scheduler
// exponential gamma 0.9, batch 4, float64, 8 sampel.
func BenchmarkMLPTimeToTargetLoss(b *testing.B) {
	const target = 400.0
	benchVerifyTargetFixture(b, func() float64 {
		recipe := benchMLPRecipeForTarget(b, 3, nil)
		defer func() { _ = recipe.Close() }()
		result, err := recipe.Train(context.Background())
		if err != nil {
			b.Fatal(err)
		}
		return result.FinalLoss
	}, func(cb *benchTargetCallback) {
		recipe := benchMLPRecipeForTarget(b, 100, cb)
		defer func() { _ = recipe.Close() }()
		_, err := recipe.Train(context.Background())
		if err != nil && !errors.Is(err, errBenchTargetReached) {
			b.Fatalf("verification train: %v", err)
		}
	}, target)

	b.Run(fmt.Sprintf("target-loss=%g/max-epochs=100", target), func(b *testing.B) {
		b.ReportAllocs()
		samplePeak, reportPeak := benchPeakHeapBytes(b)
		ctx := context.Background()
		b.ResetTimer()
		var epochs int
		var finalLoss float64
		for i := 0; i < b.N; i++ {
			b.StopTimer()
			cb := &benchTargetCallback{target: target}
			recipe := benchMLPRecipeForTarget(b, 100, cb)
			b.StartTimer()
			_, err := recipe.Train(ctx)
			if !cb.reached {
				_ = recipe.Close()
				b.Fatalf("iterasi %d: target %g tidak tercapai (epok %d loss %g)", i, target, cb.epoch, cb.loss)
			}
			if err != nil && !errors.Is(err, errBenchTargetReached) {
				_ = recipe.Close()
				b.Fatalf("iterasi %d: %v", i, err)
			}
			epochs = cb.epoch
			finalLoss = cb.loss
			samplePeak()
			b.StopTimer()
			_ = recipe.Close()
		}
		b.ReportMetric(float64(epochs), "epochs-to-target")
		b.ReportMetric(finalLoss, "final-loss")
		reportPeak()
		reportThroughput(b, float64(epochs)*8, 0)
	})
}

// BenchmarkTransformerTimeToTargetLoss mengukur waktu pelatihan sampai
// loss SFT rata-rata epok turun ke target, dari inisialisasi segar yang
// identik di setiap iterasi. Target 0,5 dipilih dari lintasan terukur
// fixture ini (loss awal ≈3,129; epok ke-7 pertama kali ≤0,5 pada pilot
// T12.3, ≈84% di bawah awal). Konfigurasi identik: seed 7, sgd lr 0.005
// (override fixture benchmark yang sudah ada), scheduler constant,
// batch 2, float32, 6 sampel per epok.
func BenchmarkTransformerTimeToTargetLoss(b *testing.B) {
	const target = 0.5
	benchVerifyTargetFixture(b, func() float64 {
		recipe := benchTransformerRecipeForTarget(b, 3, nil)
		defer func() { _ = recipe.Close() }()
		result, err := recipe.Train(context.Background())
		if err != nil {
			b.Fatal(err)
		}
		return result.FinalLoss
	}, func(cb *benchTargetCallback) {
		recipe := benchTransformerRecipeForTarget(b, 50, cb)
		defer func() { _ = recipe.Close() }()
		_, err := recipe.Train(context.Background())
		if err != nil && !errors.Is(err, errBenchTargetReached) {
			b.Fatalf("verification train: %v", err)
		}
	}, target)

	b.Run(fmt.Sprintf("target-loss=%g/max-epochs=50", target), func(b *testing.B) {
		b.ReportAllocs()
		samplePeak, reportPeak := benchPeakHeapBytes(b)
		ctx := context.Background()
		b.ResetTimer()
		var epochs int
		var finalLoss float64
		for i := 0; i < b.N; i++ {
			b.StopTimer()
			cb := &benchTargetCallback{target: target}
			recipe := benchTransformerRecipeForTarget(b, 50, cb)
			b.StartTimer()
			_, err := recipe.Train(ctx)
			if !cb.reached {
				_ = recipe.Close()
				b.Fatalf("iterasi %d: target %g tidak tercapai (epok %d loss %g)", i, target, cb.epoch, cb.loss)
			}
			if err != nil && !errors.Is(err, errBenchTargetReached) {
				_ = recipe.Close()
				b.Fatalf("iterasi %d: %v", i, err)
			}
			epochs = cb.epoch
			finalLoss = cb.loss
			samplePeak()
			b.StopTimer()
			_ = recipe.Close()
		}
		b.ReportMetric(float64(epochs), "epochs-to-target")
		b.ReportMetric(finalLoss, "final-loss")
		reportPeak()
		reportThroughput(b, float64(epochs)*6, float64(epochs)*24)
	})
}
