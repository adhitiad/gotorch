package distributed

import (
	"sync"
	"testing"
)

func TestCheckpointManagerConcurrentSaveLoad(t *testing.T) {
	dir := t.TempDir()
	manager := NewCheckpointManager(dir, 0, 1)
	var wg sync.WaitGroup
	errCh := make(chan error, 8)
	for i := 0; i < 4; i++ {
		batch := int64(i + 1)
		wg.Add(1)
		go func(b int64) {
			defer wg.Done()
			err := manager.SaveWithManifest(CheckpointWriteRequest{
				Batch:           b,
				ModelParams:     []float32{float32(b)},
				OptimizerParams: []float32{float32(b) / 10},
				RunID:           "run-race",
				Epoch:           1,
				MembershipEpoch: 1,
				Sharding:        CheckpointSharding{Strategy: ShardLayoutContiguous, TotalParameters: 1, TotalOptimizerElements: 1},
				RecoveryLimits:  ShardRecoveryLimits{MaxGatheredElements: 16},
			})
			if err != nil {
				errCh <- err
			}
		}(batch)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent save: %v", err)
	}
	latest, err := manager.LatestBatch()
	if err != nil {
		t.Fatalf("LatestBatch: %v", err)
	}
	if latest < 1 {
		t.Fatalf("latest batch = %d", latest)
	}
	if _, _, err := manager.LoadForResume(latest, ResumeContext{
		Identity:         Identity{RunID: "run-race", WorkerID: "worker-0", Rank: 0, WorldSize: 1, Epoch: 1},
		ExpectedStrategy: ShardLayoutContiguous,
	}); err != nil {
		t.Fatalf("LoadForResume: %v", err)
	}
}
