# Paket `memory`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/memory`

## Ringkasan

`memory` menyediakan `Pool` (alokator dengan cache dan batas byte), `Arena` dengan kapasitas tetap, dan `Workspace` yang mengelola beberapa arena bernama. Semua alokasi menghasilkan `storage.Storage` dengan kepemilikan eksplisit.

## Pemakaian

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/memory"
)

func main() {
	ctx := context.Background()

	pool, err := memory.NewPool(memory.DefaultPoolConfig())
	if err != nil {
 panic(err)
	}
	defer pool.Close()

	handle, err := pool.Allocate(ctx, 1024)
	if err != nil {
 panic(err)
	}
	fmt.Println(handle.Size, pool.Stats)
	if err := handle.Release(); err != nil {
 panic(err)
	}

	arena, err := memory.NewArena(4096)
	if err != nil {
 panic(err)
	}
	defer arena.Close()

	scratch, err := arena.Allocate(ctx, 64)
	if err != nil {
 panic(err)
	}
	fmt.Println(scratch.Size, arena.Stats)
	if err := scratch.Release(); err != nil {
 panic(err)
	}
	if err := arena.Reset(); err != nil {
 panic(err)
	}

	workspace := memory.NewWorkspace()
	defer workspace.Close()
	if _, err := workspace.Add("tmp", 2048); err != nil {
 panic(err)
	}
	fmt.Println(workspace.Stats)
}
```

## Kontrak

- `Pool` adalah `storage.Allocator` deterministik; byte dibiarkan terisi nol sebelum dipakai kembali.
- `Arena.Reset` dan `Arena.Close` menolak operasi bila masih ada handle hidup (`ErrArenaLive`).
- `Workspace.Close` yang gagal meninggalkan workspace tetap terbuka sehingga bisa dicoba ulang.
- Statistik mencakup byte aktif, teralokasi, cache, dan puncak. Batas `PoolConfig` dapat berarti tanpa batas bila nol.
- Error: `ErrArenaClosed`, `ErrArenaFull`, `ErrArenaLive`, `ErrMemoryLimit`, `ErrPoolClosed`, `ErrWorkspaceClosed`, `ErrWorkspaceDuplicate`, `ErrWorkspaceMissing`.
- Dengan `PoolConfig.Budget` (atau `Budget` arena/workspace), alokasi diadmission terhadap `memory.Budget` bersama: alokasi aktif pool mereservasi sebelum mengambil lock pool, kapasitas arena direservasi penuh saat dibuat dan dilepas saat `Close`, dan grant bounded parsial ditolak daripada under-accounting. `PoolStats`/`ArenaStats` mengekspos snapshot budget bila dikonfigurasi.

- Anggaran aktivasi: `BudgetAllocator` mencadangkan tiap alokasi dari `Budget` (kategori `activations` secara default) dan melepasnya saat handle storage terakhir ditutup. `nn.Context` dari `NewContextWithBudget` mengarahkan output op, snapshot tape, dan alokasi langsung `Context.NewTensor` melaluinya; teruskan `Context.BackwardContext` ke `Tape.Backward` untuk menganggarkan tensor gradien dengan cara yang sama. Temporer aritmetika autograd primitif tetap heap (lihat MEMORY_MODEL).

## Batasan

- Policy budget arena/workspace tidak boleh `queue` saat konstruksi (tidak ada context pemanggil di sana); antrean budget pool terjadi sebelum lock pool diambil sehingga release tidak dapat deadlock.
- Waiter antrean budget tidak berbatas kecuali `BudgetConfig.MaxWaiters` diatur; atur untuk budget yang terekspos ke pemanggil tak tepercaya.
- Arena tidak tumbuh otomatis; kapasitas harus dipilih saat konstruksi.
- Pool tidak melakukan defragmentasi atau penggabungan blok.

## Lihat juga

- [Paket `storage`](storage.md) · [Paket `scheduler`](scheduler.md)
- [Model memori](../../guides/MEMORY_MODEL.md)
