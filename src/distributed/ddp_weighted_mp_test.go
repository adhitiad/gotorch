package distributed

import (
	"context"
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// runMPDDPWeightedWorker menjalankan DDPTrainer.Train end-to-end dengan
// weighting sampel pada shard yang tidak seimbang (7 sampel, world 2:
// rank 0 memegang 4, rank 1 memegang 3). Data global y = 2x + 1 untuk
// x = 0..6 (diskalakan x1000 pada Input/Target).
func runMPDDPWeightedWorker(t *testing.T, cfg mpConfig) {
	t.Helper()
	transport, _ := newMPTransport(t, cfg)
	defer transport.Close()
	mpBarrier(t, cfg)
	if cfg.KillRank == cfg.Rank {
		// Simulasi crash setelah barrier: peer harus gagal lewat timeout
		// kolektif, bukan menggantung.
		os.Exit(3)
	}

	workers := make([]WorkerID, cfg.World)
	for rank := 0; rank < cfg.World; rank++ {
		workers[rank] = WorkerID(fmt.Sprintf("w%d", rank))
	}
	limits := DefaultResourceLimits()
	limits.CollectiveTimeout = 30 * time.Second
	if cfg.KillRank >= 0 {
		limits.CollectiveTimeout = 8 * time.Second
	}
	engine, err := NewNetworkCollectiveEngine(NetworkCollectiveConfig{
		Self:      workers[cfg.Rank],
		Rank:      uint32(cfg.Rank),
		WorldSize: uint32(cfg.World),
		Workers:   workers,
		RunID:     "mp-ddp-weighted",
		Epoch:     1,
		Limits:    limits,
		Transport: transport,
	})
	if err != nil {
		t.Fatalf("NewNetworkCollectiveEngine: %v", err)
	}

	model, err := nn.NewLinear("linear", nn.LinearConfig{In: 1, Out: 1, DType: dtype.Float32, Bias: true})
	if err != nil {
		t.Fatalf("NewLinear: %v", err)
	}
	defer model.Close()
	if err := setMPModelParams(t, model, cfg.Rank); err != nil {
		t.Fatalf("set parameter awal: %v", err)
	}
	lossFn, err := nn.NewMSELoss("mse", nn.ReductionMean)
	if err != nil {
		t.Fatalf("NewMSELoss: %v", err)
	}
	defer lossFn.Close()
	optimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	defer optimizer.Close()

	sampler, err := NewDistributedSampler(cfg.World, cfg.Rank, 7, ShardContiguous, 42, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}

	config := DefaultDDPConfig()
	config.Epochs = cfg.Steps
	config.GradientWeighting = GradientWeightingSamples

	resourcesFactory := func() (DDPStepResources, error) {
		tape := autograd.NewTape()
		if err := nn.RegisterOperations(tape); err != nil {
			_ = tape.Close()
			return DDPStepResources{}, err
		}
		ctx, err := nn.NewContext(tape)
		if err != nil {
			_ = tape.Close()
			return DDPStepResources{}, err
		}
		return DDPStepResources{Tape: tape, Context: ctx}, nil
	}
	stepFn := func(stepCtx context.Context, resources DDPStepResources, m nn.Module, sample DDPStepSample) (float64, error) {
		linear := m.(*nn.Linear)
		x := float32(sample.Input[0]) / 1000
		y := float32(sample.Target[0]) / 1000
		inputTensor, err := tensor.From([]float32{x}, 1, 1)
		if err != nil {
			return 0, err
		}
		targetTensor, err := tensor.From([]float32{y}, 1, 1)
		if err != nil {
			inputTensor.Close()
			return 0, err
		}
		input, err := resources.Tape.NewVariable(inputTensor, false)
		_ = inputTensor.Close()
		if err != nil {
			_ = targetTensor.Close()
			return 0, err
		}
		target, err := resources.Tape.NewVariable(targetTensor, false)
		_ = targetTensor.Close()
		if err != nil {
			return 0, err
		}
		output, err := linear.Forward(resources.Context, input)
		if err != nil {
			return 0, err
		}
		loss, err := lossFn.Forward(resources.Context, output, target)
		if err != nil {
			return 0, err
		}
		if err := resources.Tape.Backward(stepCtx, loss); err != nil {
			return 0, err
		}
		lossValue, err := loss.Value()
		if err != nil {
			return 0, err
		}
		values, err := tensor.Read[float32](lossValue)
		_ = lossValue.Close()
		if err != nil {
			return 0, err
		}
		return float64(values[0]), nil
	}

	trainer, err := NewDDPTrainerWithResources(&config, model, optimizer, resourcesFactory, stepFn, sampler, engine, nil)
	if err != nil {
		t.Fatalf("NewDDPTrainerWithResources: %v", err)
	}

	samples := make([]DDPSample, 7)
	for i := range samples {
		samples[i] = DDPSample{
			InputIDs:  []int64{int64(i * 1000)},
			TargetIDs: []int64{int64((2*i + 1) * 1000)},
		}
	}

	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
	defer cancel()
	if err := trainer.SyncParameters(ctx, 0); err != nil {
		writeMPResult(t, cfg.ResultFile, mpResult{Rank: cfg.Rank, OK: false})
		return
	}
	started := time.Now()
	if _, err := trainer.Train(ctx, samples); err != nil {
		writeMPResult(t, cfg.ResultFile, mpResult{Rank: cfg.Rank, OK: false, Elapsed: time.Since(started)})
		return
	}
	weight, bias := readMPModelParams(t, model)
	writeMPResult(t, cfg.ResultFile, mpResult{
		Rank: cfg.Rank, OK: true, Elapsed: time.Since(started), Weight: weight, Bias: bias,
	})
}

func TestMultiProcessDDPWeightedConvergence(t *testing.T) {
	if testing.Short() {
		t.Skip("multi-process integration test dilewati pada -short")
	}
	results := runMPWorkers(t, 2, "ddp-weighted", 200, 0, 0, 180*time.Second)
	if len(results) != 2 {
		t.Fatalf("results = %d, want 2", len(results))
	}
	for _, result := range results {
		if !result.OK {
			t.Fatalf("rank %d melaporkan kegagalan DDP weighted", result.Rank)
		}
		if diff := result.Weight - 2; diff > 0.1 || diff < -0.1 {
			t.Fatalf("rank %d weight=%v, want ~2", result.Rank, result.Weight)
		}
		if diff := result.Bias - 1; diff > 0.15 || diff < -0.15 {
			t.Fatalf("rank %d bias=%v, want ~1", result.Rank, result.Bias)
		}
	}
	// Toleransi antar-rank 1e-2 mengakomodasi urutan penjumlahan float32
	// all-reduce yang bergantung urutan kedatangan pesan di engine jaringan.
	if diff := results[0].Weight - results[1].Weight; diff > 1e-2 || diff < -1e-2 {
		t.Fatalf("weight antar-rank divergen: %v vs %v", results[0].Weight, results[1].Weight)
	}
	if diff := results[0].Bias - results[1].Bias; diff > 1e-2 || diff < -1e-2 {
		t.Fatalf("bias antar-rank divergen: %v vs %v", results[0].Bias, results[1].Bias)
	}
}

func TestMultiProcessDDPWeightedTLS(t *testing.T) {
	if testing.Short() {
		t.Skip("multi-process integration test dilewati pada -short")
	}
	pki := writeMutualTLSCerts(t)
	results := runMPWorkers(t, 2, "ddp-weighted", 30, 0, 0, 180*time.Second, mpRunOptions{
		certFile: pki.certFile,
		keyFile:  pki.keyFile,
		caFile:   pki.caFile,
	})
	if len(results) != 2 {
		t.Fatalf("results = %d, want 2", len(results))
	}
	for _, result := range results {
		if !result.OK {
			t.Fatalf("rank %d gagal pada transport TLS mutual", result.Rank)
		}
		if diff := result.Weight - 2; diff > 0.35 || diff < -0.35 {
			t.Fatalf("rank %d weight pada TLS = %v, want ~2 kasar", result.Rank, result.Weight)
		}
	}
	// Toleransi antar-rank lebih longgar di sini: dengan 30 epok trajektori
	// masih bergerak dan urutan penjumlahan float32 engine jaringan
	// bervariasi per rank.
	if diff := results[0].Weight - results[1].Weight; diff > 0.1 || diff < -0.1 {
		t.Fatalf("weight antar-rank pada TLS divergen: %v vs %v", results[0].Weight, results[1].Weight)
	}
}

func TestMultiProcessDDPWeightedWorkerDisconnect(t *testing.T) {
	if testing.Short() {
		t.Skip("multi-process integration test dilewati pada -short")
	}
	results := runMPWorkers(t, 2, "ddp-weighted", 60, 0, 0, 120*time.Second, mpRunOptions{
		killRank:     1,
		allowFailure: true,
	})
	if len(results) != 2 {
		t.Fatalf("results = %d, want 2", len(results))
	}
	for _, result := range results {
		if result.OK {
			t.Fatalf("rank %d melaporkan sukses padahal peer dibunuh", result.Rank)
		}
	}
}
