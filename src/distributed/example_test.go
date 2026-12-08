package distributed_test

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/distributed"
)

// ExampleShardRanges demonstrates the deterministic contiguous shard mapping
// used by distributed state sharding.
func ExampleShardRanges() {
	ranges, err := distributed.ShardRanges(distributed.ShardLayoutContiguous, 2, 5)
	if err != nil {
		panic(err)
	}
	for rank, shard := range ranges {
		fmt.Printf("%d:%d:%d:%d\n", rank, shard.Offset, shard.Length, shard.Stride)
	}
	// Output:
	// 0:0:3:1
	// 1:3:2:1
}

// ExampleGradientSyncConfig_Validate shows typed configuration validation for
// gradient synchronization.
func ExampleGradientSyncConfig_Validate() {
	valid := distributed.GradientSyncConfig{Averaging: true, PostScale: 0.5}
	invalid := distributed.GradientSyncConfig{PostScale: -1}
	fmt.Println(valid.Validate() == nil, invalid.Validate() != nil)
	// Output:
	// true true
}
