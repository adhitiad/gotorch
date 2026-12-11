# `distributed` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/distributed`

## Summary

`distributed` provides run/worker identity, membership, resource limits, transport and collectives, DDP, state sharding, and distributed checkpoints. Local operations do not use the network; distributed paths are explicit.

## Usage

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/distributed"
)

func main() {
	id := distributed.Identity{
 RunID: "run-42",
 WorkerID: "worker-0",
 Rank: 0,
 WorldSize: 2,
 Epoch: 1,
	}
	if err := id.Validate; err != nil {
 panic(err)
	}

	world := distributed.WorldID{RunID: distributed.RunID("run-42"), Epoch: 1, WorldSize: 2}
	membership := distributed.NewMembership(world)
	added, err := membership.Register(id)
	if err != nil {
 panic(err)
	}
	fmt.Println(added, membership.Len(), membership.Version)

	limits := distributed.DefaultResourceLimits()
	fmt.Println(limits.Validate(), distributed.MaxMessageSize)

	ranges, err := distributed.ShardRanges(distributed.ShardLayoutContiguous, 2, 10)
	if err != nil {
 panic(err)
	}
	fmt.Println(ranges)
}
```

## Contracts

- `Identity` is the tuple `(RunID, WorkerID, rank, worldSize, epoch)`; `Validate` rejects empty or inconsistent values with `errs.ErrInvalidDistributedID`.
- `Membership` versions every change; `Snapshot` returns identities so changes cannot corrupt iteration.
- `ResourceLimits` bounds message/tensor sizes, rank counts, and timeouts. `IsResourceLimit` recognizes `ResourceLimitError`.
- Collectives (`Broadcast`, `AllReduce`, `Reduce`, `AllGather`, `ReduceScatter`, `Barrier`) use `CollectiveEngine` with explicit rank/worldSize and `context.Context` for deadlines.
- Network endpoints require TLS with client-certificate verification; `AllowInsecure`, `NoopAuthenticator`, and `NoopTransport` are for testing only.
- Checkpoints can be written with a manifest (`SaveWithManifest`) and validated on resume (`ValidateForResume`).

## Limitations

- `TCPTransport` is available for network control messages and collectives; network endpoints require TLS with client-certificate verification, and `AllowInsecure` is only for local tests.
- Parameter sharding is experimental, with configurable gathering bounds (`ShardRecoveryLimits`).
- Local operations must not silently use the network.

## See also

- [Distributed guide](../../guides/DISTRIBUTED.md)
- [`training` package](training.md) · [`data` package](data.md)
