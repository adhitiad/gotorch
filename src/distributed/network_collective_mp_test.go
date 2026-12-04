package distributed

import (
	"context"
	"fmt"
	"testing"
	"time"
)

// TestMultiProcessNetworkCollectives menjalankan NetworkCollectiveEngine
// sebagai proses OS terpisah melalui TCP loopback dan memverifikasi keenam
// operasi kolektif yang didukung API publik.
func TestMultiProcessNetworkCollectives(t *testing.T) {
	if testing.Short() {
		t.Skip("multi-process integration test dilewati pada -short")
	}
	for _, world := range []int{2, 3} {
		world := world
		t.Run(fmt.Sprintf("workers=%d", world), func(t *testing.T) {
			results := runMPWorkers(t, world, "network", 3, 24, 0, 120*time.Second)
			for _, result := range results {
				if !result.OK {
					t.Fatalf("rank %d melaporkan kegagalan kolektif", result.Rank)
				}
			}
		})
	}
}

func runMPNetworkWorker(t *testing.T, cfg mpConfig) {
	t.Helper()
	transport, _ := newMPTransport(t, cfg)
	defer transport.Close()
	mpBarrier(t, cfg)

	workers := make([]WorkerID, cfg.World)
	for rank := 0; rank < cfg.World; rank++ {
		workers[rank] = WorkerID(fmt.Sprintf("w%d", rank))
	}
	limits := DefaultResourceLimits()
	limits.MaxMessageSize = 100
	limits.CollectiveTimeout = 30 * time.Second
	engine, err := NewNetworkCollectiveEngine(NetworkCollectiveConfig{
		Self:      workers[cfg.Rank],
		Rank:      uint32(cfg.Rank),
		WorldSize: uint32(cfg.World),
		Workers:   workers,
		RunID:     "mp-network-collective",
		Epoch:     1,
		Limits:    limits,
		Transport: transport,
	})
	if err != nil {
		t.Fatalf("NewNetworkCollectiveEngine: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()
	rank := uint32(cfg.Rank)
	world := uint32(cfg.World)
	started := time.Now()
	for step := 0; step < cfg.Steps; step++ {
		root := uint32(step) % world
		value := func(r uint32) float64 {
			return float64(r+1) + 0.5*float64(step)
		}
		local := make([]float64, cfg.Vector)
		for i := range local {
			local[i] = value(rank) * float64(i+1)
		}

		var broadcastInput *Tensor
		if rank == root {
			broadcastInput = float64Tensor(local)
		}
		broadcast, err := engine.Broadcast(ctx, broadcastInput, root)
		if err != nil {
			t.Fatalf("broadcast step %d: %v", step, err)
		}
		wantBroadcast := make([]float64, cfg.Vector)
		for i := range wantBroadcast {
			wantBroadcast[i] = value(root) * float64(i+1)
		}
		if err := checkFloat64s("broadcast", bytesToFloat64s(broadcast.Data), wantBroadcast, 1e-9); err != nil {
			t.Fatalf("step %d: %v", step, err)
		}

		reduced, err := engine.AllReduce(ctx, float64Tensor(local))
		if err != nil {
			t.Fatalf("all-reduce step %d: %v", step, err)
		}
		summedValue := 0.0
		for r := uint32(0); r < world; r++ {
			summedValue += value(r)
		}
		wantReduced := make([]float64, cfg.Vector)
		for i := range wantReduced {
			wantReduced[i] = summedValue * float64(i+1)
		}
		if err := checkFloat64s("all-reduce", bytesToFloat64s(reduced.Data), wantReduced, 1e-9); err != nil {
			t.Fatalf("step %d: %v", step, err)
		}

		gathered, err := engine.AllGather(ctx, float64Tensor(local))
		if err != nil {
			t.Fatalf("all-gather step %d: %v", step, err)
		}
		wantGathered := make([]float64, 0, cfg.Vector*cfg.World)
		for r := uint32(0); r < world; r++ {
			for i := 0; i < cfg.Vector; i++ {
				wantGathered = append(wantGathered, value(r)*float64(i+1))
			}
		}
		if err := checkFloat64s("all-gather", bytesToFloat64s(gathered.Data), wantGathered, 1e-9); err != nil {
			t.Fatalf("step %d: %v", step, err)
		}

		scattered, err := engine.ReduceScatter(ctx, float64Tensor(local))
		if err != nil {
			t.Fatalf("reduce-scatter step %d: %v", step, err)
		}
		segment := cfg.Vector / cfg.World
		wantScattered := make([]float64, segment)
		for i := 0; i < segment; i++ {
			index := int(rank)*segment + i
			for r := uint32(0); r < world; r++ {
				wantScattered[i] += value(r) * float64(index+1)
			}
		}
		if err := checkFloat64s("reduce-scatter", bytesToFloat64s(scattered.Data), wantScattered, 1e-9); err != nil {
			t.Fatalf("step %d: %v", step, err)
		}

		rootReduced, err := engine.Reduce(ctx, float64Tensor(local), root)
		if err != nil {
			t.Fatalf("reduce step %d: %v", step, err)
		}
		if rank == root {
			if rootReduced == nil {
				t.Fatalf("reduce step %d: root received nil", step)
			}
			if err := checkFloat64s("reduce", bytesToFloat64s(rootReduced.Data), wantReduced, 1e-9); err != nil {
				t.Fatalf("step %d: %v", step, err)
			}
		} else if rootReduced != nil {
			t.Fatalf("reduce step %d: non-root rank %d received a result", step, rank)
		}

		if err := engine.Barrier(ctx); err != nil {
			t.Fatalf("barrier step %d: %v", step, err)
		}
	}
	writeMPResult(t, cfg.ResultFile, mpResult{Rank: cfg.Rank, OK: true, Elapsed: time.Since(started)})
}
