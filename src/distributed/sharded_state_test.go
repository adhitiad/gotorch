package distributed

import (
	"context"
	"errors"
	"testing"

	"github.com/adhitiad/gotorch/src/errs"
)

func TestShardLayoutContract(t *testing.T) {
	cases := []struct {
		layout ShardLayout
		name   string
	}{
		{ShardLayoutContiguous, "contiguous"},
		{ShardLayoutInterleaved, "interleaved"},
	}
	for _, tc := range cases {
		if got := tc.layout.String(); got != tc.name {
			t.Fatalf("layout string = %q, want %q", got, tc.name)
		}
		if err := tc.layout.Validate(); err != nil {
			t.Fatalf("layout %s should be valid: %v", tc.name, err)
		}
		parsed, err := ParseShardLayout(tc.name)
		if err != nil {
			t.Fatalf("ParseShardLayout(%q): %v", tc.name, err)
		}
		if parsed != tc.layout {
			t.Fatalf("parsed layout = %d, want %d", parsed, tc.layout)
		}
	}

	if err := ShardLayout(9).Validate(); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("invalid layout should return ErrInvalidArgument, got %v", err)
	}
	if _, err := ParseShardLayout("unknown"); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("unknown layout should return ErrInvalidArgument, got %v", err)
	}
}

func TestShardRangesAreDeterministicAndComplete(t *testing.T) {
	contiguous, err := ShardRanges(ShardLayoutContiguous, 3, 8)
	if err != nil {
		t.Fatalf("contiguous ranges: %v", err)
	}
	wantContiguous := []ShardRange{
		{Offset: 0, Length: 3, Stride: 1},
		{Offset: 3, Length: 3, Stride: 1},
		{Offset: 6, Length: 2, Stride: 1},
	}
	assertShardRanges(t, contiguous, wantContiguous)

	interleaved, err := ShardRanges(ShardLayoutInterleaved, 3, 8)
	if err != nil {
		t.Fatalf("interleaved ranges: %v", err)
	}
	wantInterleaved := []ShardRange{
		{Offset: 0, Length: 3, Stride: 3},
		{Offset: 1, Length: 3, Stride: 3},
		{Offset: 2, Length: 2, Stride: 3},
	}
	assertShardRanges(t, interleaved, wantInterleaved)

	seen := make(map[int64]bool)
	for _, r := range interleaved {
		for i := int64(0); i < r.Length; i++ {
			index := r.Offset + i*r.Stride
			if seen[index] {
				t.Fatalf("index %d duplicated in interleaved ranges", index)
			}
			seen[index] = true
		}
	}
	for index := int64(0); index < 8; index++ {
		if !seen[index] {
			t.Fatalf("index %d missing from interleaved ranges", index)
		}
	}
}

func assertShardRanges(t *testing.T, got, want []ShardRange) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("range count = %d, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("range[%d] = %+v, want %+v", i, got[i], want[i])
		}
	}
}

func TestShardRangesRejectInvalidInput(t *testing.T) {
	if _, err := ShardRanges(ShardLayout(0), 2, 4); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("invalid layout should fail, got %v", err)
	}
	if _, err := ShardRanges(ShardLayoutContiguous, 0, 4); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("zero world size should fail, got %v", err)
	}
	if _, err := ShardRanges(ShardLayoutContiguous, 2, -1); !errors.Is(err, errs.ErrInvalidArgument) {
		t.Fatalf("negative total should fail, got %v", err)
	}
	tooLarge := DefaultResourceLimits().MaxWorldSize + 1
	if _, err := ShardRanges(ShardLayoutContiguous, tooLarge, 4); !IsResourceLimit(err) {
		t.Fatalf("oversized world should return resource limit error, got %v", err)
	}
	config := DefaultShardedStateConfig(tooLarge, 0)
	if _, err := NewShardedStateManager(config); !IsResourceLimit(err) {
		t.Fatalf("oversized manager config should return resource limit error, got %v", err)
	}
}

func TestShardedStateManagerShardDeterministic(t *testing.T) {
	params := []float32{0, 1, 2, 3, 4, 5, 6, 7}
	optimizer := []float32{10, 11, 12, 13, 14, 15, 16, 17}

	cases := []struct {
		layout ShardLayout
		want   []float32
	}{
		{ShardLayoutContiguous, []float32{3, 4, 5}},
		{ShardLayoutInterleaved, []float32{1, 4, 7}},
	}
	for _, tc := range cases {
		config := DefaultShardedStateConfig(3, 1)
		config.Layout = tc.layout
		manager, err := NewShardedStateManager(config)
		if err != nil {
			t.Fatalf("NewShardedStateManager: %v", err)
		}
		if err := manager.Shard(params, optimizer); err != nil {
			t.Fatalf("Shard: %v", err)
		}
		local := manager.LocalShards()
		if len(local.Parameters) != len(tc.want) {
			t.Fatalf("local parameter count = %d, want %d", len(local.Parameters), len(tc.want))
		}
		for i, want := range tc.want {
			if local.Parameters[i] != want {
				t.Fatalf("layout %s parameter[%d] = %g, want %g", tc.layout, i, local.Parameters[i], want)
			}
		}

		version := manager.Version()
		if err := manager.Shard(params, optimizer); err != nil {
			t.Fatalf("repeat Shard: %v", err)
		}
		if manager.Version() != version+1 {
			t.Fatalf("version after repeat shard = %d, want %d", manager.Version(), version+1)
		}
		if got := manager.LocalShards(); !sameVector(got, local) {
			t.Fatal("repeated Shard produced different local state")
		}
	}
}

func TestShardedStateManagerGatherRoundTrip(t *testing.T) {
	params := []float32{0, 1, 2, 3, 4, 5, 6, 7}
	optimizer := []float32{80, 81, 82, 83, 84, 85, 86, 87}

	for _, layout := range []ShardLayout{ShardLayoutContiguous, ShardLayoutInterleaved} {
		config := DefaultShardedStateConfig(3, 0)
		config.Layout = layout
		gatherer, err := NewShardedStateManager(config)
		if err != nil {
			t.Fatalf("NewShardedStateManager: %v", err)
		}

		for rank := uint32(0); rank < 3; rank++ {
			rankConfig := config
			rankConfig.Rank = rank
			manager, err := NewShardedStateManager(rankConfig)
			if err != nil {
				t.Fatalf("NewShardedStateManager(rank %d): %v", rank, err)
			}
			if err := manager.Shard(params, optimizer); err != nil {
				t.Fatalf("Shard(rank %d): %v", rank, err)
			}
			if err := gatherer.SetPeerShard(rank, manager.LocalShards()); err != nil {
				t.Fatalf("SetPeerShard(%d): %v", rank, err)
			}
		}

		version := gatherer.Version()
		first, err := gatherer.Gather(context.Background())
		if err != nil {
			t.Fatalf("Gather: %v", err)
		}
		assertFloat32Slice(t, first.Parameters, params)
		assertFloat32Slice(t, first.Optimizer, optimizer)

		second, err := gatherer.Gather(context.Background())
		if err != nil {
			t.Fatalf("repeat Gather: %v", err)
		}
		if !sameVector(first, second) {
			t.Fatal("repeated Gather returned different state")
		}
		if gatherer.Version() != version {
			t.Fatalf("Gather changed version from %d to %d", version, gatherer.Version())
		}
	}
}

func assertFloat32Slice(t *testing.T, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("length = %d, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("value[%d] = %g, want %g", i, got[i], want[i])
		}
	}
}

func TestShardedStateManagerPeerIdempotency(t *testing.T) {
	config := DefaultShardedStateConfig(2, 0)
	manager, err := NewShardedStateManager(config)
	if err != nil {
		t.Fatalf("NewShardedStateManager: %v", err)
	}
	shard := ShardedStateVector{Parameters: []float32{1, 2}}
	if err := manager.SetPeerShard(1, shard); err != nil {
		t.Fatalf("SetPeerShard: %v", err)
	}
	version := manager.Version()
	if err := manager.SetPeerShard(1, shard); err != nil {
		t.Fatalf("duplicate SetPeerShard: %v", err)
	}
	if manager.Version() != version {
		t.Fatal("duplicate peer shard changed version")
	}
	conflict := ShardedStateVector{Parameters: []float32{9, 2}}
	if err := manager.SetPeerShard(1, conflict); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("conflicting peer shard should fail, got %v", err)
	}
	if manager.Version() != version {
		t.Fatal("conflicting peer shard changed version")
	}
}

func TestShardedStateManagerGatherBoundsAndFailures(t *testing.T) {
	config := DefaultShardedStateConfig(2, 0)
	config.MaxGatherElements = 4
	manager, err := NewShardedStateManager(config)
	if err != nil {
		t.Fatalf("NewShardedStateManager: %v", err)
	}
	if err := manager.Shard([]float32{1, 2, 3, 4, 5}, nil); !IsResourceLimit(err) {
		t.Fatalf("Shard over bound should return resource limit error, got %v", err)
	}
	if err := manager.SetPeerShard(0, ShardedStateVector{Parameters: []float32{1, 2, 3}}); err != nil {
		t.Fatalf("SetPeerShard(0): %v", err)
	}
	if err := manager.SetPeerShard(1, ShardedStateVector{Parameters: []float32{4, 5, 6}}); err != nil {
		t.Fatalf("SetPeerShard(1): %v", err)
	}
	if _, err := manager.Gather(context.Background()); !IsResourceLimit(err) {
		t.Fatalf("Gather over bound should return resource limit error, got %v", err)
	}

	missing, err := NewShardedStateManager(DefaultShardedStateConfig(2, 0))
	if err != nil {
		t.Fatalf("NewShardedStateManager(missing): %v", err)
	}
	if _, err := missing.Gather(context.Background()); !errors.Is(err, errs.ErrInvalidState) {
		t.Fatalf("missing peer shard should fail, got %v", err)
	}
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := missing.Gather(cancelled); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled gather should fail, got %v", err)
	}
	//lint:ignore SA1012 nil context is the behavior under test (must be rejected)
	if _, err := missing.Gather(nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("nil context should fail, got %v", err)
	}
}

func TestShardedStateManagerRestoreAndLimits(t *testing.T) {
	config := DefaultShardedStateConfig(2, 0)
	manager, err := NewShardedStateManager(config)
	if err != nil {
		t.Fatalf("NewShardedStateManager: %v", err)
	}
	shards := map[uint32]ShardedStateVector{
		0: {Parameters: []float32{1, 2}},
		1: {Parameters: []float32{3, 4}},
	}
	if err := manager.Restore(context.Background(), shards); err != nil {
		t.Fatalf("Restore: %v", err)
	}
	assertFloat32Slice(t, manager.LocalShards().Parameters, []float32{1, 2})
	gathered, err := manager.Gather(context.Background())
	if err != nil {
		t.Fatalf("Gather after restore: %v", err)
	}
	assertFloat32Slice(t, gathered.Parameters, []float32{1, 2, 3, 4})

	limits := manager.RecoveryLimits()
	if limits.ElasticWorldResize || limits.MissingShardRecovery || limits.Replication {
		t.Fatal("experimental sharded state must not claim unsupported recovery features")
	}
	if err := limits.Validate(); err != nil {
		t.Fatalf("documented limits should be valid: %v", err)
	}
	limits.Replication = true
	if err := limits.Validate(); !errors.Is(err, errs.ErrUnsupportedOperation) {
		t.Fatalf("unsupported recovery claim should fail, got %v", err)
	}
}
