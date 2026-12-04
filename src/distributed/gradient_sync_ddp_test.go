package distributed

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/nn"
	"github.com/adhitiad/gotorch/src/optim"
	"github.com/adhitiad/gotorch/src/tensor"
)

func TestGradientSynchronizerAllReduceAveragesGradients(t *testing.T) {
	const world = 2
	workers := []WorkerID{"w0", "w1"}
	hub := newLoopHub(workers, 4096)
	engines := make([]*NetworkCollectiveEngine, world)
	transports := make([]*loopTransport, world)
	for rank := 0; rank < world; rank++ {
		transport := hub.transport(workers[rank])
		transports[rank] = transport
		engine, err := NewNetworkCollectiveEngine(NetworkCollectiveConfig{
			Self: workers[rank], Rank: uint32(rank), WorldSize: world,
			Workers: workers, RunID: "grad-sync", Epoch: 1,
			Limits: DefaultResourceLimits(), Transport: transport,
		})
		if err != nil {
			t.Fatalf("NewNetworkCollectiveEngine(%d): %v", rank, err)
		}
		engines[rank] = engine
	}
	defer func() {
		for _, transport := range transports {
			_ = transport.Close()
		}
	}()

	type rankResult struct {
		values []float64
		err    error
	}
	results := make(chan rankResult, world)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	for rank := 0; rank < world; rank++ {
		rank := rank
		go func() {
			model, err := nn.NewLinear("linear", nn.LinearConfig{In: 2, Out: 1, DType: dtype.Float64, Bias: false})
			if err != nil {
				results <- rankResult{err: err}
				return
			}
			defer model.Close()
			if err := model.Parameters()[0].Parameter.Update(func(values []float64) ([]float64, error) {
				for i := range values {
					values[i] = float64(i + 1)
				}
				return values, nil
			}); err != nil {
				results <- rankResult{err: err}
				return
			}

			tape, err := nn.NewTape()
			if err != nil {
				results <- rankResult{err: err}
				return
			}
			defer tape.Close()
			nnCtx, err := nn.NewContext(tape)
			if err != nil {
				results <- rankResult{err: err}
				return
			}
			input, err := tensor.From([]float64{1, 1}, 1, 2)
			if err != nil {
				results <- rankResult{err: err}
				return
			}
			inputVar, err := tape.NewVariable(input, false)
			input.Close()
			if err != nil {
				results <- rankResult{err: err}
				return
			}
			output, err := model.Forward(nnCtx, inputVar)
			if err != nil {
				results <- rankResult{err: err}
				return
			}
			scaleValue := float64(rank + 1)
			scaleTensor, err := tensor.From([]float64{scaleValue})
			if err != nil {
				results <- rankResult{err: err}
				return
			}
			scale, err := tape.NewVariable(scaleTensor, false)
			scaleTensor.Close()
			if err != nil {
				results <- rankResult{err: err}
				return
			}
			loss, err := tape.Mul(output, scale)
			if err != nil {
				results <- rankResult{err: err}
				return
			}
			if err := tape.Backward(ctx, loss); err != nil {
				results <- rankResult{err: err}
				return
			}

			sync, err := NewGradientSynchronizer(engines[rank], world, GradientSyncConfig{Averaging: true})
			if err != nil {
				results <- rankResult{err: err}
				return
			}
			if err := sync.Sync(ctx, nnCtx, model.Parameters()); err != nil {
				results <- rankResult{err: err}
				return
			}
			grad, err := nnCtx.Gradient(model.Parameters()[0].Parameter)
			if err != nil {
				results <- rankResult{err: err}
				return
			}
			values, err := tensor.Read[float64](grad)
			grad.Close()
			results <- rankResult{values: values, err: err}
		}()
	}

	var first []float64
	for i := 0; i < world; i++ {
		result := <-results
		if result.err != nil {
			t.Fatalf("rank result: %v", result.err)
		}
		want := []float64{1.5, 1.5}
		for j := range want {
			if diff := result.values[j] - want[j]; diff > 1e-9 || diff < -1e-9 {
				t.Fatalf("grad[%d]=%v, want %v", j, result.values[j], want[j])
			}
		}
		if first == nil {
			first = append([]float64(nil), result.values...)
		} else {
			for j := range first {
				if diff := result.values[j] - first[j]; diff > 1e-9 || diff < -1e-9 {
					t.Fatalf("rank gradients diverged at %d: %v vs %v", j, result.values, first)
				}
			}
		}
	}
}

func TestDDPTrainerWithResourcesSyncsAutogradGradients(t *testing.T) {
	const world = 2
	workers := []WorkerID{"w0", "w1"}
	hub := newLoopHub(workers, 4096)
	transports := make([]*loopTransport, world)
	engines := make([]*NetworkCollectiveEngine, world)
	for rank := 0; rank < world; rank++ {
		transport := hub.transport(workers[rank])
		transports[rank] = transport
		engine, err := NewNetworkCollectiveEngine(NetworkCollectiveConfig{
			Self: workers[rank], Rank: uint32(rank), WorldSize: world,
			Workers: workers, RunID: "ddp-resources", Epoch: 1,
			Limits: DefaultResourceLimits(), Transport: transport,
		})
		if err != nil {
			t.Fatalf("NewNetworkCollectiveEngine(%d): %v", rank, err)
		}
		engines[rank] = engine
	}
	defer func() {
		for _, transport := range transports {
			_ = transport.Close()
		}
	}()

	errCh := make(chan error, world)
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	for rank := 0; rank < world; rank++ {
		rank := rank
		go func() {
			model, err := nn.NewLinear("linear", nn.LinearConfig{In: 1, Out: 1, DType: dtype.Float64, Bias: true})
			if err != nil {
				errCh <- err
				return
			}
			defer model.Close()
			if err := setLinearParams(model, 1, 0); err != nil {
				errCh <- err
				return
			}
			optimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.1})
			if err != nil {
				errCh <- err
				return
			}
			defer optimizer.Close()
			sampler, err := NewDistributedSampler(world, rank, 8, ShardContiguous, 42, false, false)
			if err != nil {
				errCh <- err
				return
			}
			config := DefaultDDPConfig()
			config.Epochs = 200
			trainer, err := NewDDPTrainerWithResources(&config, model, optimizer, func() (DDPStepResources, error) {
				tape, err := nn.NewTape()
				if err != nil {
					return DDPStepResources{}, err
				}
				nnCtx, err := nn.NewContext(tape)
				if err != nil {
					tape.Close()
					return DDPStepResources{}, err
				}
				return DDPStepResources{Tape: tape, Context: nnCtx}, nil
			}, func(stepCtx context.Context, resources DDPStepResources, model nn.Module, sample DDPStepSample) (float64, error) {
				linear, ok := model.(*nn.Linear)
				if !ok {
					return 0, fmt.Errorf("expected *nn.Linear, got %T", model)
				}
				x := float64(sample.Input[0]) / 8
				inputTensor, err := tensor.From([]float64{x}, 1, 1)
				if err != nil {
					return 0, err
				}
				targetTensor, err := tensor.From([]float64{2*x + 1}, 1, 1)
				if err != nil {
					return 0, err
				}
				input, err := resources.Tape.NewVariable(inputTensor, false)
				inputTensor.Close()
				if err != nil {
					return 0, err
				}
				target, err := resources.Tape.NewVariable(targetTensor, false)
				targetTensor.Close()
				if err != nil {
					return 0, err
				}
				output, err := linear.Forward(resources.Context, input)
				if err != nil {
					return 0, err
				}
				lossFn, err := nn.NewMSELoss("mse", nn.ReductionMean)
				if err != nil {
					return 0, err
				}
				defer lossFn.Close()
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
				values, err := tensor.Read[float64](lossValue)
				lossValue.Close()
				if err != nil {
					return 0, err
				}
				return values[0], nil
			}, sampler, engines[rank], nil)
			if err != nil {
				errCh <- err
				return
			}

			if err := trainer.SyncParameters(ctx, 0); err != nil {
				errCh <- err
				return
			}
			samples := make([]DDPSample, 8)
			for i := range samples {
				x := int64(i)
				samples[i] = DDPSample{InputIDs: []int64{x}, TargetIDs: []int64{2*x + 1}}
			}
			if _, err := trainer.Train(ctx, samples); err != nil {
				errCh <- err
				return
			}
			weight, bias, err := readLinearParams(model)
			if err != nil {
				errCh <- err
				return
			}
			if diff := weight - 2; diff > 0.05 || diff < -0.05 {
				errCh <- fmt.Errorf("rank %d weight=%v", rank, weight)
				return
			}
			if diff := bias - 1; diff > 0.05 || diff < -0.05 {
				errCh <- fmt.Errorf("rank %d bias=%v", rank, bias)
				return
			}
			errCh <- nil
		}()
	}
	for i := 0; i < world; i++ {
		if err := <-errCh; err != nil {
			t.Fatal(err)
		}
	}
}

func TestTaskAssignerRescheduleFailedWorker(t *testing.T) {
	assigner := NewTaskAssigner(RoundRobinTaskAssignment)
	assigner.RegisterWorker("w0", 4)
	assigner.RegisterWorker("w1", 4)
	assigner.RegisterWorker("w2", 4)

	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	assigner.mu.Lock()
	assigner.workers["w0"].tasks = []TaskAssignment{
		{TaskID: "t1", Payload: []byte("a"), MaxRetries: 1, RetryCount: 1},
		{TaskID: "t2", Payload: []byte("b"), MaxRetries: 2},
	}
	assigner.mu.Unlock()

	result, err := assigner.RescheduleFailedWorker(ctx, "w0")
	if err != nil {
		t.Fatalf("RescheduleFailedWorker: %v", err)
	}
	if len(result.Reassigned) != 1 {
		t.Fatalf("reassigned=%d, want 1", len(result.Reassigned))
	}
	if len(result.DeadLettered) != 1 {
		t.Fatalf("deadLettered=%d, want 1", len(result.DeadLettered))
	}
	if _, ok := assigner.workers["w0"]; ok {
		t.Fatal("failed worker should be unregistered")
	}
	if got := len(assigner.PendingTasks("w1")) + len(assigner.PendingTasks("w2")); got != 1 {
		t.Fatalf("healthy pending=%d, want 1", got)
	}
	if result.Reassigned[0].RetryCount != 1 {
		t.Fatalf("retry count=%d, want 1", result.Reassigned[0].RetryCount)
	}
}

func TestTaskAssignerRescheduleIsAtomicOnInsufficientCapacity(t *testing.T) {
	assigner := NewTaskAssigner(RoundRobinTaskAssignment)
	assigner.RegisterWorker("w0", 2)
	assigner.RegisterWorker("w1", 1)
	assigner.mu.Lock()
	assigner.workers["w0"].tasks = []TaskAssignment{{TaskID: "t1"}, {TaskID: "t2"}}
	assigner.workers["w1"].tasks = []TaskAssignment{{TaskID: "busy"}}
	assigner.mu.Unlock()

	_, err := assigner.RescheduleFailedWorker(context.Background(), "w0")
	if !IsResourceLimit(err) {
		t.Fatalf("expected ResourceLimitError, got %v", err)
	}
	if got := assigner.PendingTasks("w0"); len(got) != 2 {
		t.Fatalf("failed queue should remain intact, got %d", len(got))
	}
}

func TestRecoverForRankValidatesRank(t *testing.T) {
	manager := NewCheckpointManager(t.TempDir(), 0, 2)
	_, err := manager.RecoverForRank(2)
	if !errors.Is(err, errs.ErrInvalidDistributedID) {
		t.Fatalf("expected ErrInvalidDistributedID, got %v", err)
	}
}

func setLinearParams(model nn.Module, weight, bias float64) error {
	for _, named := range model.Parameters() {
		value := weight
		if named.Name == "bias" || strings.HasSuffix(named.Name, ".bias") {
			value = bias
		}
		if err := named.Parameter.Update(func(values []float64) ([]float64, error) {
			out := make([]float64, len(values))
			for i := range out {
				out[i] = value
			}
			return out, nil
		}); err != nil {
			return err
		}
	}
	return nil
}

func readLinearParams(model nn.Module) (float64, float64, error) {
	var weight, bias float64
	for _, named := range model.Parameters() {
		value := named.Parameter.Value()
		if value == nil {
			return 0, 0, errs.ErrInvalidState
		}
		values, err := tensor.Read[float64](value)
		if err != nil {
			return 0, 0, fmt.Errorf("read parameter %q: %w", named.Name, err)
		}
		if len(values) == 0 {
			return 0, 0, fmt.Errorf("empty parameter %s", named.Name)
		}
		switch {
		case named.Name == "weight" || strings.HasSuffix(named.Name, ".weight"):
			weight = values[0]
		case named.Name == "bias" || strings.HasSuffix(named.Name, ".bias"):
			bias = values[0]
		}
	}
	return weight, bias, nil
}
