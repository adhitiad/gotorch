# Paket `distributed`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/distributed`

## Ringkasan

`distributed` menyediakan identitas run/worker, keanggotaan, batas sumber daya, transport dan kolektif, DDP, sharding state, serta checkpoint terdistribusi. Operasi lokal tidak memakai jaringan; jalur distributed bersifat eksplisit.

## Pemakaian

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

## Kontrak

- `Identity` adalah pasangan `(RunID, WorkerID, rank, worldSize, epoch)`; `Validate` menolak nilai kosong atau inkonsisten dengan `errs.ErrInvalidDistributedID`.
- `Membership` mencatat versi untuk setiap perubahan; `Snapshot` mengembalikan identitas agar perubahan tidak merusak iterasi.
- `ResourceLimits` membatasi ukuran pesan/tensor, jumlah rank, dan timeout. `IsResourceLimit` mengenali `ResourceLimitError`.
- Kolektif (`Broadcast`, `AllReduce`, `Reduce`, `AllGather`, `ReduceScatter`, `Barrier`) memakai `CollectiveEngine` dengan rank/worldSize eksplisit dan `context.Context` untuk deadline.
- Endpoint jaringan mewajibkan TLS dengan verifikasi sertifikat klien; `AllowInsecure`, `NoopAuthenticator`, dan `NoopTransport` hanya untuk pengujian.
- Checkpoint dapat ditulis dengan manifest (`SaveWithManifest`) dan divalidasi saat resume (`ValidateForResume`).

## Batasan

- `TCPTransport` tersedia untuk pesan kontrol dan kolektif jaringan; endpoint jaringan mewajibkan TLS dengan verifikasi sertifikat klien, dan `AllowInsecure` hanya untuk pengujian lokal.
- Sharding parameter bersifat eksperimen dengan batas gathering yang harus dikonfigurasi (`ShardRecoveryLimits`).
- Operasi lokal tidak boleh diam-diam memakai jaringan.

## Lihat juga

- [Panduan distributed](../../guides/DISTRIBUTED.md)
- [Paket `training`](training.md) · [Paket `data`](data.md)
