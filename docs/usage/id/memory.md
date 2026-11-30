# Paket `memory`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/memory` · Fase: P4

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
	fmt.Println(handle.Size(), pool.Stats())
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
	fmt.Println(scratch.Size(), arena.Stats())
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
	fmt.Println(workspace.Stats())
}
```

## Kontrak

- `Pool` adalah `storage.Allocator` deterministik; byte dibiarkan terisi nol sebelum dipakai kembali.
- `Arena.Reset()` dan `Arena.Close()` menolak operasi bila masih ada handle hidup (`ErrArenaLive`).
- `Workspace.Close()` yang gagal meninggalkan workspace tetap terbuka sehingga bisa dicoba ulang.
- Statistik mencakup byte aktif, teralokasi, cache, dan puncak. Batas `PoolConfig` dapat berarti tanpa batas bila nol.
- Error: `ErrArenaClosed`, `ErrArenaFull`, `ErrArenaLive`, `ErrMemoryLimit`, `ErrPoolClosed`, `ErrWorkspaceClosed`, `ErrWorkspaceDuplicate`, `ErrWorkspaceMissing`.

## Batasan

- Arena tidak tumbuh otomatis; kapasitas harus dipilih saat konstruksi.
- Pool tidak melakukan defragmentasi atau penggabungan blok.

## Lihat juga

- [Paket `storage`](storage.md) · [Paket `scheduler`](scheduler.md)
- [Model memori](../../MEMORY_MODEL.md)
