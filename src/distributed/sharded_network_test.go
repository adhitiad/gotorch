package distributed

import (
	"context"
	"errors"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

func runTwoRankSharded(t *testing.T, layout ShardLayout, fn func(t *testing.T, rank int, state *NetworkedShardedState) error) {
	t.Helper()
	workers := []WorkerID{"w0", "w1"}
	hub := newLoopHub(workers, 4096)
	transports := make([]*loopTransport, 2)
	engines := make([]*NetworkCollectiveEngine, 2)
	for rank := 0; rank < 2; rank++ {
		transport := hub.transport(workers[rank])
		transports[rank] = transport
		engine, err := NewNetworkCollectiveEngine(NetworkCollectiveConfig{
			Self: workers[rank], Rank: uint32(rank), WorldSize: 2,
			Workers: workers, RunID: "sharded-test", Epoch: 1,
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

	errCh := make(chan error, 2)
	var wg sync.WaitGroup
	for rank := 0; rank < 2; rank++ {
		rank := rank
		wg.Add(1)
		go func() {
			defer wg.Done()
			state, err := NewNetworkedShardedState(engines[rank], uint32(rank), 2, layout, 1<<20)
			if err != nil {
				errCh <- err
				return
			}
			errCh <- fn(t, rank, state)
		}()
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		if err != nil {
			t.Fatal(err)
		}
	}
}

func equalFloat32Slices(left, right []float32) bool {
	if len(left) != len(right) {
		return false
	}
	for i := range left {
		if left[i] != right[i] {
			return false
		}
	}
	return true
}

func TestNetworkedShardedStateGatherAndReduceScatter(t *testing.T) {
	for _, layout := range []ShardLayout{ShardLayoutContiguous, ShardLayoutInterleaved} {
		t.Run(layout.String(), func(t *testing.T) {
			full := []float32{0, 1, 2, 3, 4, 5, 6}
			runTwoRankSharded(t, layout, func(t *testing.T, rank int, state *NetworkedShardedState) error {
				ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
				defer cancel()

				local, err := state.LocalShard(full, 7)
				if err != nil {
					return err
				}
				gathered, err := state.AllGather(ctx, 7, local)
				if err != nil {
					return err
				}
				if !equalFloat32Slices(gathered, full) {
					return errors.New("all-gather mismatch")
				}

				grads := make([]float32, len(full))
				for i, value := range full {
					grads[i] = value * float32(rank+1)
				}
				shard, err := state.ReduceScatterGrads(ctx, 7, grads)
				if err != nil {
					return err
				}
				ranges, err := ShardRanges(layout, 2, 7)
				if err != nil {
					return err
				}
				want := make([]float32, ranges[rank].Length)
				for i := range want {
					want[i] = 3 * full[ranges[rank].Offset+int64(i)*ranges[rank].Stride]
				}
				if !equalFloat32Slices(shard, want) {
					return errors.New("reduce-scatter mismatch")
				}
				return nil
			})
		})
	}
}

func TestNetworkedShardedStateCheckpointRoundTrip(t *testing.T) {
	fullParams := []float32{0, 1, 2, 3, 4, 5, 6}
	fullOptimizer := []float32{10, 11, 12, 13, 14, 15, 16}
	dirs := []string{filepath.Join(t.TempDir(), "rank0"), filepath.Join(t.TempDir(), "rank1")}
	workers := []WorkerID{"w0", "w1"}

	runTwoRankSharded(t, ShardLayoutContiguous, func(t *testing.T, rank int, state *NetworkedShardedState) error {
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		defer cancel()

		manager := NewCheckpointManager(dirs[rank], uint32(rank), 2)
		if err := state.SaveCheckpoint(manager, 5, fullParams, fullOptimizer, "run-shard", 2, 1, map[string]string{"k": "v"}); err != nil {
			return err
		}

		resume := ResumeContext{
			Identity: Identity{
				RunID: "run-shard", WorkerID: string(workers[rank]),
				Rank: uint32(rank), WorldSize: 2, Epoch: 1,
			},
			ExpectedStrategy: ShardLayoutContiguous,
		}
		loadedParams, loadedOptimizer, err := state.LoadShardCheckpoint(manager, 5, resume)
		if err != nil {
			return err
		}
		wantParams, err := state.LocalShard(fullParams, 7)
		if err != nil {
			return err
		}
		wantOptimizer, err := state.LocalShard(fullOptimizer, 7)
		if err != nil {
			return err
		}
		if !equalFloat32Slices(loadedParams, wantParams) || !equalFloat32Slices(loadedOptimizer, wantOptimizer) {
			return errors.New("loaded shard mismatch")
		}

		gathered, err := state.AllGather(ctx, 7, loadedParams)
		if err != nil {
			return err
		}
		if !equalFloat32Slices(gathered, fullParams) {
			return errors.New("all-gather after reload mismatch")
		}
		return nil
	})
}

func TestNetworkedShardedStateBoundsAndMismatch(t *testing.T) {
	workers := []WorkerID{"w0", "w1"}
	hub := newLoopHub(workers, 64)
	transport := hub.transport(workers[0])
	defer transport.Close()
	engine, err := NewNetworkCollectiveEngine(NetworkCollectiveConfig{
		Self: workers[0], Rank: 0, WorldSize: 2,
		Workers: workers, RunID: "sharded-bounds", Epoch: 1,
		Limits: DefaultResourceLimits(), Transport: transport,
	})
	if err != nil {
		t.Fatalf("NewNetworkCollectiveEngine: %v", err)
	}

	if _, err := NewNetworkedShardedState(engine, 0, 3, ShardLayoutContiguous, 16); !errors.Is(err, errs.ErrInvalidDistributedID) {
		t.Fatalf("world mismatch konstruktor: %v, want ErrInvalidDistributedID", err)
	}

	state, err := NewNetworkedShardedState(engine, 0, 2, ShardLayoutContiguous, 2)
	if err != nil {
		t.Fatalf("NewNetworkedShardedState: %v", err)
	}
	ctx := context.Background()
	if _, err := state.AllGather(ctx, 7, []float32{0, 1, 2, 3}); err == nil {
		t.Fatal("all-gather melebihi batas harus gagal sebelum kolektif")
	} else {
		var limitErr *ResourceLimitError
		if !errors.As(err, &limitErr) {
			t.Fatalf("error batas bukan ResourceLimitError: %v", err)
		}
	}
	if _, err := state.LocalShard([]float32{1, 2}, 7); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("LocalShard panjang salah: %v, want ErrInvalidArgument", err)
	}
}

func TestNetworkedShardedStateWithTopology(t *testing.T) {
	topology := &Topology{
		WorldSize: 2, NumNodes: 1, WorkersPerNode: 2,
		Nodes: []Node{{
			NodeID: "node0",
			Workers: []Worker{
				{Rank: 0, LocalRank: 0, WorkerID: "w0"},
				{Rank: 1, LocalRank: 1, WorkerID: "w1"},
			},
		}},
	}
	identity, err := topology.RankIdentityForRank(1)
	if err != nil {
		t.Fatalf("RankIdentityForRank: %v", err)
	}
	if identity.NodeID != "node0" || identity.LocalRank != 1 || identity.WorldSize != 2 {
		t.Fatalf("identity = %+v", identity)
	}
	if _, err := topology.RankIdentityForRank(7); !errors.Is(err, errs.ErrInvalidDistributedID) {
		t.Fatalf("rank absen: %v, want ErrInvalidDistributedID", err)
	}

	workers := []WorkerID{"w0", "w1"}
	hub := newLoopHub(workers, 64)
	transport := hub.transport(workers[1])
	defer transport.Close()
	engine, err := NewNetworkCollectiveEngine(NetworkCollectiveConfig{
		Self: workers[1], Rank: 1, WorldSize: 2,
		Workers: workers, RunID: "sharded-topology", Epoch: 1,
		Limits: DefaultResourceLimits(), Transport: transport,
	})
	if err != nil {
		t.Fatalf("NewNetworkCollectiveEngine: %v", err)
	}
	state, err := NewNetworkedShardedStateWithTopology(engine, topology, 1, ShardLayoutContiguous, 1024)
	if err != nil {
		t.Fatalf("NewNetworkedShardedStateWithTopology: %v", err)
	}
	if state.Topology() == nil || state.Rank() != 1 || state.WorldSize() != 2 {
		t.Fatalf("state topology = %v rank=%d world=%d", state.Topology(), state.Rank(), state.WorldSize())
	}
	if _, err := NewNetworkedShardedStateWithTopology(engine, topology, 9, ShardLayoutContiguous, 1024); err == nil {
		t.Fatal("rank di luar topologi harus ditolak")
	}
}
