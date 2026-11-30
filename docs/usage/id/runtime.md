# Paket `runtime`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/runtime` · Fase: P0

## Ringkasan

`runtime.Manager` mengoordinasikan lifecycle komponen dengan `Start`/`Stop` yang jelas dan shutdown berurutan terbalik. Ini adalah kontrak lifecycle, bukan scheduler eksekusi kernel.

## Pemakaian

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/runtime"
)

type comp struct{ name string }

func (c comp) Name() string                        { return c.name }
func (c comp) Start(ctx context.Context) error     { fmt.Println("start", c.name); return nil }
func (c comp) Stop(ctx context.Context) error      { fmt.Println("stop", c.name); return nil }

func main() {
	ctx := context.Background()
	manager, err := runtime.NewManager(comp{"scheduler"}, comp{"memory"})
	if err != nil {
		panic(err)
	}
	if err := manager.Start(ctx); err != nil {
		panic(err)
	}
	fmt.Println(manager.State())
	if err := manager.Close(ctx); err != nil {
		panic(err)
	}
	fmt.Println(manager.State())
}
```

## Kontrak

- `Component.Start` harus membersihkan pekerjaan parsialnya sendiri sebelum mengembalikan error.
- `Manager.Start` menghentikan komponen yang sudah berhasil start jika ada kegagalan (rollback).
- `Manager.Close` memanggil `Stop` dalam urutan terbalik terhadap `Start` dan menghormati `context.Context`.
- `State()` melaporkan posisi lifecycle; nilai `String()` tersedia untuk logging.

## Batasan

- `Manager` tidak menjadwalkan tugas dan tidak memiliki health check atau hot-reload.
- Komponen harus aman jika `Stop` dipanggil setelah start gagal.

## Lihat juga

- [Paket `scheduler`](scheduler.md)
- [Arsitektur](../../ARCHITECTURE.md)
