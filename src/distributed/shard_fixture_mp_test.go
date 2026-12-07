package distributed

import (
	"slices"
	"testing"
	"time"
)

// runMPShardFixtureWorker menghitung shard deterministik rank ini
// (seed 42, shuffle aktif, epok dari variabel Steps harness, numData dari
// Vector harness) dan melaporkannya lewat result file agar proses induk
// dapat memverifikasi fixture yang sama dari proses terpisah.
func runMPShardFixtureWorker(t *testing.T, cfg mpConfig, strategy DistributedSamplerStrategy) {
	t.Helper()
	mpBarrier(t, cfg)
	sampler, err := NewDistributedSampler(cfg.World, cfg.Rank, cfg.Vector, strategy, 42, true, false)
	if err != nil {
		t.Fatalf("NewDistributedSampler: %v", err)
	}
	sampler.SetEpoch(int64(cfg.Steps))
	indices := sampler.Indices()
	writeMPResult(t, cfg.ResultFile, mpResult{Rank: cfg.Rank, OK: true, Indices: indices})
}

// TestMultiProcessShardFixtureDeterministic memverifikasi bahwa shard yang
// dihitung proses worker terpisah identik dengan konstruksi single-process
// di induk, saling lepas, dan lengkap — fixture deterministik lintas
// proses untuk partitioning terdistribusi.
func TestMultiProcessShardFixtureDeterministic(t *testing.T) {
	if testing.Short() {
		t.Skip("multi-process integration test dilewati pada -short")
	}
	const (
		world   = 3
		numData = 11
		epoch   = 1
	)
	for _, tc := range []struct {
		name     string
		mode     string
		strategy DistributedSamplerStrategy
	}{
		{name: "contiguous", mode: "shard-fixture", strategy: ShardContiguous},
		{name: "interleaved", mode: "shard-fixture-interleaved", strategy: ShardInterleaved},
	} {
		t.Run(tc.name, func(t *testing.T) {
			results := runMPWorkers(t, world, tc.mode, epoch, numData, 0, 90*time.Second)
			if len(results) != world {
				t.Fatalf("results = %d, want %d", len(results), world)
			}
			seen := make(map[int]int)
			for _, result := range results {
				if !result.OK {
					t.Fatalf("rank %d melaporkan kegagalan", result.Rank)
				}
				expected, err := NewDistributedSampler(world, result.Rank, numData, tc.strategy, 42, true, false)
				if err != nil {
					t.Fatalf("NewDistributedSampler induk rank %d: %v", result.Rank, err)
				}
				expected.SetEpoch(epoch)
				want := expected.Indices()
				if !slices.Equal(result.Indices, want) {
					t.Fatalf("rank %d indices lintas-proses = %v, want %v", result.Rank, result.Indices, want)
				}
				for _, index := range result.Indices {
					seen[index]++
					if seen[index] > 1 {
						t.Fatalf("indeks %d muncul lebih dari sekali lintas proses", index)
					}
				}
			}
			if len(seen) != numData {
				t.Fatalf("gabungan shard lintas-proses = %d unik, want %d lengkap", len(seen), numData)
			}
		})
	}
}
