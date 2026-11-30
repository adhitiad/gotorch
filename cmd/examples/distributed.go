package main

import (
	"context"
	"fmt"
	"io"
	"os"

	"github.com/adhitiad/gotorch/src/distributed"
)

func runDistributed(out io.Writer) error {
	ctx := context.Background()
	const (
		worldSize uint32 = 2
		rank      uint32 = 0
		batch     int64  = 7
	)

	identity := distributed.Identity{
		RunID:     "example-run",
		WorkerID:  "worker-0",
		Rank:      rank,
		WorldSize: worldSize,
		Epoch:     1,
	}
	if err := identity.Validate(); err != nil {
		return fmt.Errorf("Validate identity: %w", err)
	}
	world := distributed.WorldID{
		RunID:     distributed.RunID(identity.RunID),
		Epoch:     identity.Epoch,
		WorldSize: worldSize,
	}
	membership := distributed.NewMembership(world)
	added, err := membership.Register(identity)
	if err != nil {
		return fmt.Errorf("Register local identity: %w", err)
	}
	peer := identity
	peer.WorkerID = "worker-1"
	peer.Rank = 1
	if _, err := membership.Register(peer); err != nil {
		return fmt.Errorf("Register peer identity: %w", err)
	}
	fmt.Fprintf(out, "stage=1 run=%s worker=%s rank=%d world=%d added=%t members=%d version=%d\n",
		identity.RunID, identity.WorkerID, identity.Rank, identity.WorldSize,
		added, membership.Len(), membership.Version())

	limits := distributed.DefaultResourceLimits()
	if err := limits.Validate(); err != nil {
		return fmt.Errorf("Validate limits: %w", err)
	}
	transport := distributed.NewNoopTransport(4)
	defer transport.Close()
	peerID, err := (distributed.NoopAuthenticator{}).AuthenticatePeer(ctx, "worker-1")
	if err != nil {
		return fmt.Errorf("AuthenticatePeer: %w", err)
	}
	fmt.Fprintf(out, "stage=2 limits_valid=true transport=noop peer=%s authenticated=%t\n", peerID, peerID == "worker-1")

	sampler, err := distributed.NewDistributedSampler(int(worldSize), int(rank), 10,
		distributed.ShardContiguous, 7, false, false)
	if err != nil {
		return fmt.Errorf("NewDistributedSampler: %w", err)
	}
	ranges, err := distributed.ShardRanges(distributed.ShardLayoutContiguous, worldSize, 8)
	if err != nil {
		return fmt.Errorf("ShardRanges: %w", err)
	}
	fmt.Fprintf(out, "stage=2 strategy=%s indices=%v ranges=%d:%d:%d,%d:%d:%d\n",
		sampler.Strategy, sampler.Indices(),
		ranges[0].Offset, ranges[0].Length, ranges[0].Stride,
		ranges[1].Offset, ranges[1].Length, ranges[1].Stride)

	collectives := distributed.NewCollectiveEngine(rank, worldSize, limits)
	payload := &distributed.Tensor{
		Data:  []byte{1, 2, 3, 4},
		DType: "float32",
		Shape: []int64{4},
	}
	reduced, err := collectives.AllReduce(ctx, payload)
	if err != nil {
		return fmt.Errorf("AllReduce: %w", err)
	}
	fmt.Fprintf(out, "stage=3 collective=all_reduce simulated=true bytes=%d dtype=%s shape=%v\n",
		len(reduced.Data), reduced.DType, reduced.Shape)

	shards, err := distributed.NewShardedStateManager(distributed.DefaultShardedStateConfig(worldSize, rank))
	if err != nil {
		return fmt.Errorf("NewShardedStateManager: %w", err)
	}
	parameters := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	optimizerState := []float32{0.1, 0.2, 0.3, 0.4}
	if err := shards.Shard(parameters, optimizerState); err != nil {
		return fmt.Errorf("Shard: %w", err)
	}
	local := shards.LocalShards()
	fmt.Fprintf(out, "stage=4 version=%d local_parameters=%v local_optimizer=%v\n",
		shards.Version(), local.Parameters, local.Optimizer)

	dir, err := os.MkdirTemp("", "gotorch-example-distributed-")
	if err != nil {
		return fmt.Errorf("MkdirTemp: %w", err)
	}
	defer os.RemoveAll(dir)
	checkpoints := distributed.NewCheckpointManager(dir, rank, worldSize)
	if err := checkpoints.SaveWithManifest(distributed.CheckpointWriteRequest{
		Batch:           batch,
		ModelParams:     local.Parameters,
		OptimizerParams: local.Optimizer,
		RunID:           distributed.RunID(identity.RunID),
		Epoch:           identity.Epoch,
		MembershipEpoch: identity.Epoch,
		Metadata:        map[string]string{"example": "distributed"},
		Sharding: distributed.CheckpointSharding{
			Strategy:               distributed.ShardLayoutContiguous,
			TotalParameters:        int64(len(parameters)),
			TotalOptimizerElements: int64(len(optimizerState)),
		},
		RecoveryLimits: shards.RecoveryLimits(),
	}); err != nil {
		return fmt.Errorf("SaveWithManifest: %w", err)
	}
	_, manifest, err := checkpoints.LoadForResume(batch, distributed.ResumeContext{
		Identity:         identity,
		ExpectedStrategy: distributed.ShardLayoutContiguous,
	})
	if err != nil {
		return fmt.Errorf("LoadForResume: %w", err)
	}
	fmt.Fprintf(out, "stage=5 checkpoint_batch=%d run=%s rank=%d resumable=%t shards=%d manifest_version=%d\n",
		manifest.Batch, manifest.RunID, manifest.Rank, manifest.Resumable,
		len(manifest.Shards), manifest.Version)
	return nil
}
