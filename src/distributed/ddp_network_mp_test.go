package distributed

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/autograd"
	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

// TestMultiProcessDDPWithNetworkEngine membuktikan DDPTrainer menggunakan
// NetworkCollectiveEngine untuk broadcast parameter dan all-reduce gradient
// pada dua proses OS melalui TCP loopback.
func TestMultiProcessDDPWithNetworkEngine(t *testing.T) {
	if testing.Short() {
		t.Skip("multi-process integration test dilewati pada -short")
	}
	results := runMPWorkers(t, 2, "ddp", 600, 0, 0, 180*time.Second)
	for _, result := range results {
		if !result.OK {
			t.Fatalf("rank %d melaporkan kegagalan DDP", result.Rank)
		}
	}
}

func runMPDDPWorker(t *testing.T, cfg mpConfig) {
	t.Helper()
	transport, _ := newMPTransport(t, cfg)
	defer transport.Close()
	mpBarrier(t, cfg)

	workers := make([]WorkerID, cfg.World)
	for rank := 0; rank < cfg.World; rank++ {
		workers[rank] = WorkerID(fmt.Sprintf("w%d", rank))
	}
	engine, err := NewNetworkCollectiveEngine(NetworkCollectiveConfig{
		Self:      workers[cfg.Rank],
		Rank:      uint32(cfg.Rank),
		WorldSize: uint32(cfg.World),
		Workers:   workers,
		RunID:     "mp-ddp-network",
		Epoch:     1,
		Limits:    DefaultResourceLimits(),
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

	optimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.1})
	if err != nil {
		t.Fatalf("NewSGD: %v", err)
	}
	defer optimizer.Close()

	sampler, err := NewDistributedSampler(cfg.World, cfg.Rank, 8, ShardContiguous, 42, false, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	bootstrapTape, err := nn.NewTape()
	if err != nil {
		t.Fatalf("NewTape: %v", err)
	}
	defer bootstrapTape.Close()
	bootstrapCtx, err := nn.NewContext(bootstrapTape)
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}
	ddpConfig := DefaultDDPConfig()
	stepFn := func(context.Context, nn.Module, DDPStepSample) (float64, error) { return 0, nil }
	ddp, err := NewDDPTrainer(&ddpConfig, model, optimizer, bootstrapTape, bootstrapCtx, stepFn, sampler, engine, nil)
	if err != nil {
		t.Fatalf("NewDDPTrainer: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 120*time.Second)
	defer cancel()
	if err := ddp.SyncParameters(ctx, 0); err != nil {
		t.Fatalf("SyncParameters: %v", err)
	}
	if weight, bias := readMPModelParams(t, model); weight != 1 || bias != 0 {
		t.Fatalf("setelah broadcast weight=%v bias=%v, want 1 dan 0", weight, bias)
	}

	params := make([]optim.Param, 0, len(model.Parameters()))
	for _, named := range model.Parameters() {
		params = append(params, optim.Param{Name: named.Name, Parameter: named.Parameter})
	}

	// Global data x = 0, 1/8, ..., 7/8 dengan y = 2x + 1.
	start := cfg.Rank * 4
	xs := make([]float64, 4)
	for i := range xs {
		xs[i] = float64(start+i) / 8
	}
	started := time.Now()
	for step := 0; step < cfg.Steps; step++ {
		tape, err := nn.NewTape()
		if err != nil {
			t.Fatalf("NewTape step %d: %v", step, err)
		}
		nnCtx, err := nn.NewContext(tape)
		if err != nil {
			tape.Close()
			t.Fatalf("NewContext step %d: %v", step, err)
		}
		var total *autograd.Variable
		for _, x := range xs {
			inputTensor, err := tensor.From([]float32{float32(x)}, 1, 1)
			if err != nil {
				t.Fatalf("tensor input: %v", err)
			}
			targetTensor, err := tensor.From([]float32{float32(2*x + 1)}, 1, 1)
			if err != nil {
				t.Fatalf("tensor target: %v", err)
			}
			input, err := tape.NewVariable(inputTensor, false)
			inputTensor.Close()
			if err != nil {
				t.Fatalf("NewVariable input: %v", err)
			}
			target, err := tape.NewVariable(targetTensor, false)
			targetTensor.Close()
			if err != nil {
				t.Fatalf("NewVariable target: %v", err)
			}
			output, err := model.Forward(nnCtx, input)
			if err != nil {
				t.Fatalf("Forward: %v", err)
			}
			loss, err := lossFn.Forward(nnCtx, output, target)
			if err != nil {
				t.Fatalf("MSE: %v", err)
			}
			if total == nil {
				total = loss
			} else if total, err = tape.Add(total, loss); err != nil {
				t.Fatalf("Add loss: %v", err)
			}
		}
		scaleTensor, err := tensor.From([]float32{float32(1 / float64(len(xs)))})
		if err != nil {
			t.Fatalf("tensor scale: %v", err)
		}
		scale, err := tape.NewVariable(scaleTensor, false)
		scaleTensor.Close()
		if err != nil {
			t.Fatalf("NewVariable scale: %v", err)
		}
		scaled, err := tape.Mul(total, scale)
		if err != nil {
			t.Fatalf("Mul scale: %v", err)
		}
		if err := tape.Backward(ctx, scaled); err != nil {
			tape.Close()
			t.Fatalf("Backward step %d: %v", step, err)
		}
		// DDPTrainer menyimpan tape/context; setiap langkah memakai snapshot
		// parameter terbaru sehingga context harus diperbarui sebelum sync.
		ddp.tape = tape
		ddp.ctx = nnCtx
		if err := ddp.syncGradients(ctx); err != nil {
			tape.Close()
			t.Fatalf("syncGradients step %d: %v", step, err)
		}
		if err := optimizer.Step(nnCtx, params); err != nil {
			tape.Close()
			t.Fatalf("optimizer step %d: %v", step, err)
		}
		if err := tape.Close(); err != nil {
			t.Fatalf("tutup tape step %d: %v", step, err)
		}
	}

	weight, bias := readMPModelParams(t, model)
	if diff := weight - 2; diff > 1e-2 || diff < -1e-2 {
		t.Fatalf("weight=%v, want ~2", weight)
	}
	if diff := bias - 1; diff > 1e-2 || diff < -1e-2 {
		t.Fatalf("bias=%v, want ~1", bias)
	}
	writeMPResult(t, cfg.ResultFile, mpResult{Rank: cfg.Rank, OK: true, Elapsed: time.Since(started)})
}

func setMPModelParams(t *testing.T, model nn.Module, rank int) error {
	t.Helper()
	for _, named := range model.Parameters() {
		isBias := strings.Contains(named.Name, "bias")
		err := named.Parameter.Update(func(values []float64) ([]float64, error) {
			for i := range values {
				if isBias {
					values[i] = float64(rank) * 10
				} else {
					values[i] = float64(rank + 1)
				}
			}
			return values, nil
		})
		if err != nil {
			return fmt.Errorf("%s: %w", named.Name, err)
		}
	}
	return nil
}

func readMPModelParams(t *testing.T, model nn.Module) (weight, bias float64) {
	t.Helper()
	for _, named := range model.Parameters() {
		value := named.Parameter.Value()
		if value == nil {
			t.Fatalf("parameter %s tidak tersedia", named.Name)
		}
		values, err := tensor.Read[float32](value)
		if err != nil {
			t.Fatalf("read %s: %v", named.Name, err)
		}
		if len(values) == 0 {
			t.Fatalf("parameter %s kosong", named.Name)
		}
		if strings.Contains(named.Name, "bias") {
			bias = float64(values[0])
		} else {
			weight = float64(values[0])
		}
	}
	return weight, bias
}
