package distributed

import (
	"context"
	"fmt"
	"path/filepath"
	"testing"
	"time"
)

// runMPShardedWorker menjalankan satu rank state sharded jaringan: shard
// vektor dikenal, all-gather merekonstruksi, reduce-scatter menjumlahkan
// gradien, lalu shard disimpan dan dimuat ulang dari checkpoint manifest
// untuk diverifikasi putaran penuh restart.
func runMPShardedWorker(t *testing.T, cfg mpConfig) {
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
		RunID:     "mp-sharded",
		Epoch:     1,
		Limits:    DefaultResourceLimits(),
		Transport: transport,
	})
	if err != nil {
		t.Fatalf("NewNetworkCollectiveEngine: %v", err)
	}
	state, err := NewNetworkedShardedState(engine, uint32(cfg.Rank), uint32(cfg.World), ShardLayoutContiguous, 1<<20)
	if err != nil {
		t.Fatalf("NewNetworkedShardedState: %v", err)
	}

	full := []float32{-3, -1.5, 0, 1.5, 3, 4.5, 6}
	fullOptimizer := []float32{10, 11, 12, 13, 14, 15, 16}
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()

	local, err := state.LocalShard(full, 7)
	if err != nil {
		t.Fatalf("LocalShard: %v", err)
	}
	gathered, err := state.AllGather(ctx, 7, local)
	if err != nil {
		t.Fatalf("AllGather: %v", err)
	}
	if !equalFloat32Slices(gathered, full) {
		t.Fatalf("all-gather mismatch: %v want %v", gathered, full)
	}

	grads := make([]float32, len(full))
	for i, value := range full {
		grads[i] = value * float32(cfg.Rank+1)
	}
	shard, err := state.ReduceScatterGrads(ctx, 7, grads)
	if err != nil {
		t.Fatalf("ReduceScatterGrads: %v", err)
	}
	ranges, err := ShardRanges(ShardLayoutContiguous, uint32(cfg.World), 7)
	if err != nil {
		t.Fatalf("ShardRanges: %v", err)
	}
	want := make([]float32, ranges[cfg.Rank].Length)
	for i := range want {
		want[i] = 3 * full[ranges[cfg.Rank].Offset+int64(i)*ranges[cfg.Rank].Stride]
	}
	if !equalFloat32Slices(shard, want) {
		t.Fatalf("reduce-scatter mismatch: %v want %v", shard, want)
	}

	dir := filepath.Join(filepath.Dir(cfg.ResultFile), fmt.Sprintf("shards-%d", cfg.Rank))
	manager := NewCheckpointManager(dir, uint32(cfg.Rank), uint32(cfg.World))
	if err := state.SaveCheckpoint(manager, 1, full, fullOptimizer, "mp-sharded", 1, 1, nil); err != nil {
		t.Fatalf("SaveCheckpoint: %v", err)
	}
	resume := ResumeContext{
		Identity: Identity{
			RunID: "mp-sharded", WorkerID: string(workers[cfg.Rank]),
			Rank: uint32(cfg.Rank), WorldSize: uint32(cfg.World), Epoch: 1,
		},
		ExpectedStrategy: ShardLayoutContiguous,
	}
	loadedParams, loadedOptimizer, err := state.LoadShardCheckpoint(manager, 1, resume)
	if err != nil {
		t.Fatalf("LoadShardCheckpoint: %v", err)
	}
	wantOptimizer, err := state.LocalShard(fullOptimizer, 7)
	if err != nil {
		t.Fatalf("LocalShard optimizer: %v", err)
	}
	if !equalFloat32Slices(loadedParams, local) || !equalFloat32Slices(loadedOptimizer, wantOptimizer) {
		t.Fatalf("shard termuat tidak sama: params %v optimizer %v", loadedParams, loadedOptimizer)
	}
	regathered, err := state.AllGather(ctx, 7, loadedParams)
	if err != nil {
		t.Fatalf("AllGather setelah muat ulang: %v", err)
	}
	if !equalFloat32Slices(regathered, full) {
		t.Fatalf("all-gather setelah muat ulang mismatch: %v", regathered)
	}

	writeMPResult(t, cfg.ResultFile, mpResult{Rank: cfg.Rank, OK: true})
}

func TestMultiProcessShardedStateRoundTrip(t *testing.T) {
	if testing.Short() {
		t.Skip("multi-process integration test dilewati pada -short")
	}
	results := runMPWorkers(t, 2, "sharded", 0, 0, 0, 120*time.Second)
	if len(results) != 2 {
		t.Fatalf("results = %d, want 2", len(results))
	}
	for _, result := range results {
		if !result.OK {
			t.Fatalf("rank %d melaporkan kegagalan state sharded", result.Rank)
		}
	}
}
