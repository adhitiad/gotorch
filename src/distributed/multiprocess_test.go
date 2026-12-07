package distributed

import (
	"fmt"
	"os"
	"testing"
	"time"
)

// TestMultiProcessAllReduceOnOneMachine menjalankan worker sebagai proses OS
// terpisah dan memverifikasi all-reduce nyata melalui TCP loopback.
func TestMultiProcessAllReduceOnOneMachine(t *testing.T) {
	if testing.Short() {
		t.Skip("multi-process integration test dilewati pada -short")
	}
	for _, world := range []int{2, 3} {
		world := world
		t.Run(fmt.Sprintf("workers=%d", world), func(t *testing.T) {
			results := runMPWorkers(t, world, "allreduce", 5, 257, 0, 90*time.Second)
			for _, result := range results {
				if !result.OK {
					t.Fatalf("rank %d melaporkan all-reduce gagal", result.Rank)
				}
			}
		})
	}
}

// TestMeasureMultiProcessScaling mengukur strong-scaling efficiency untuk
// jumlah worker 1, 2 dan 4. Test ini opt-in karena meluncurkan banyak proses.
func TestMeasureMultiProcessScaling(t *testing.T) {
	if os.Getenv("GOTORCH_DISTRIBUTED_SCALING") != "1" {
		t.Skip("set GOTORCH_DISTRIBUTED_SCALING=1 untuk mengukur scaling efficiency")
	}
	if testing.Short() {
		t.Skip("pengukuran scaling dilewati pada -short")
	}

	calibration := runMPWorkers(t, 1, "calibrate", 0, 0, 0, 30*time.Second)
	if len(calibration) != 1 || calibration[0].Iterations == 0 {
		t.Fatal("kalibrasi workload tidak menghasilkan iterasi")
	}
	totalWork := calibration[0].Iterations

	const (
		steps  = 8
		vector = 1024
		reps   = 3
	)
	worldSizes := []int{1, 2, 4}
	var baseline time.Duration
	for _, world := range worldSizes {
		elapsedSamples := make([]time.Duration, 0, reps)
		syncSamples := make([]time.Duration, 0, reps)
		for rep := 0; rep < reps; rep++ {
			results := runMPWorkers(t, world, "scaling", steps, vector, totalWork, 90*time.Second)
			var slowest time.Duration
			var slowestSync time.Duration
			for _, result := range results {
				if !result.OK {
					t.Fatalf("world=%d rank=%d melaporkan kegagalan", world, result.Rank)
				}
				if result.Elapsed > slowest {
					slowest = result.Elapsed
					slowestSync = result.Sync
				}
			}
			elapsedSamples = append(elapsedSamples, slowest)
			syncSamples = append(syncSamples, slowestSync)
		}
		elapsed := medianDuration(elapsedSamples)
		sync := medianDuration(syncSamples)
		if world == 1 {
			baseline = elapsed
		}
		efficiency := float64(baseline) / (float64(world) * float64(elapsed))
		t.Logf("world=%d elapsed=%s sync=%s efficiency=%.4f", world, elapsed, sync, efficiency)
	}
}

// TestMPWorkerProcess adalah entry point subprocess untuk test multi-process.
func TestMPWorkerProcess(t *testing.T) {
	if os.Getenv(mpWorkerEnv) != "1" {
		t.Skip("bukan subprocess worker")
	}
	cfg, err := readMPConfig()
	if err != nil {
		t.Fatalf("konfigurasi worker: %v", err)
	}
	switch cfg.Mode {
	case "allreduce":
		runMPAllReduceWorker(t, cfg)
	case "calibrate":
		runMPCalibrateWorker(t, cfg)
	case "scaling":
		runMPScalingWorker(t, cfg)
	case "network":
		runMPNetworkWorker(t, cfg)
	case "ddp":
		runMPDDPWorker(t, cfg)
	case "ddp-weighted":
		runMPDDPWeightedWorker(t, cfg)
	case "sharded":
		runMPShardedWorker(t, cfg)
	case "shard-fixture":
		runMPShardFixtureWorker(t, cfg, ShardContiguous)
	case "shard-fixture-interleaved":
		runMPShardFixtureWorker(t, cfg, ShardInterleaved)
	default:
		t.Fatalf("mode worker tidak dikenal: %q", cfg.Mode)
	}
}
