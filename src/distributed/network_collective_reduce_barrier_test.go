package distributed

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestNetworkCollectiveReduceToRoot(t *testing.T) {
	const root = uint32(1)
	runLoopCollectiveRanks(t, 3, DefaultResourceLimits(), func(ctx context.Context, rank uint32, engine *NetworkCollectiveEngine) error {
		local := float64Tensor([]float64{float64(rank + 1), float64((rank + 1) * 10)})
		result, err := engine.Reduce(ctx, local, root)
		if err != nil {
			return err
		}
		if rank != root {
			if result != nil {
				return fmt.Errorf("non-root rank %d received a reduce result", rank)
			}
			return nil
		}
		if result == nil {
			return errors.New("root received nil reduce result")
		}
		return checkFloat64s("reduce", bytesToFloat64s(result.Data), []float64{6, 60}, 1e-9)
	})
}

func TestNetworkCollectiveBarrierAndOrderedSequence(t *testing.T) {
	runLoopCollectiveRanks(t, 3, DefaultResourceLimits(), func(ctx context.Context, rank uint32, engine *NetworkCollectiveEngine) error {
		if err := engine.Barrier(ctx); err != nil {
			return fmt.Errorf("barrier: %w", err)
		}
		local := float64Tensor([]float64{float64(rank + 1)})
		result, err := engine.AllReduce(ctx, local)
		if err != nil {
			return fmt.Errorf("all reduce after barrier: %w", err)
		}
		if err := engine.Barrier(ctx); err != nil {
			return fmt.Errorf("second barrier: %w", err)
		}
		return checkFloat64s("post-barrier all reduce", bytesToFloat64s(result.Data), []float64{6}, 1e-9)
	})
}

func TestNetworkCollectiveReduceRejectsInvalidRoot(t *testing.T) {
	engine, err := NewNetworkCollectiveEngine(NetworkCollectiveConfig{
		Self:      "w0",
		Rank:      0,
		WorldSize: 1,
		Workers:   []WorkerID{"w0"},
		RunID:     "reduce-invalid-root",
		Epoch:     1,
		Limits:    DefaultResourceLimits(),
		Transport: NewNoopTransport(1),
	})
	if err != nil {
		t.Fatalf("NewNetworkCollectiveEngine: %v", err)
	}
	if _, err := engine.Reduce(context.Background(), float64Tensor([]float64{1}), 1); !errors.Is(err, errs.ErrInvalidDistributedID) {
		t.Fatalf("expected ErrInvalidDistributedID, got %v", err)
	}
}

func TestNetworkCollectiveBarrierSingleRank(t *testing.T) {
	engine, err := NewNetworkCollectiveEngine(NetworkCollectiveConfig{
		Self:      "w0",
		Rank:      0,
		WorldSize: 1,
		Workers:   []WorkerID{"w0"},
		RunID:     "barrier-single",
		Epoch:     1,
		Limits:    DefaultResourceLimits(),
		Transport: NewNoopTransport(1),
	})
	if err != nil {
		t.Fatalf("NewNetworkCollectiveEngine: %v", err)
	}
	if err := engine.Barrier(context.Background()); err != nil {
		t.Fatalf("single-rank barrier: %v", err)
	}
}

func TestCollectiveEngineReduceAndBarrier(t *testing.T) {
	engine := NewCollectiveEngine(0, 1, DefaultResourceLimits())
	tensor := float64Tensor([]float64{4, 5})
	result, err := engine.Reduce(context.Background(), tensor, 0)
	if err != nil {
		t.Fatalf("Reduce: %v", err)
	}
	if result != tensor {
		t.Fatal("single-rank local reduce should return the input tensor on root")
	}
	if err := engine.Barrier(context.Background()); err != nil {
		t.Fatalf("Barrier: %v", err)
	}
}

func TestCollectiveTypeNames(t *testing.T) {
	if CollectiveTypeReduce.String() != "reduce" || CollectiveTypeBarrier.String() != "barrier" {
		t.Fatalf("names = %q/%q", CollectiveTypeReduce, CollectiveTypeBarrier)
	}
}
