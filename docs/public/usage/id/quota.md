# Paket `quota`

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/quota`

## Ringkasan

Paket quota menegakkan budget resource per tenant dengan reservasi multi-dimensi yang transaksional: request, concurrency, token, queue, byte memori, byte mapped, byte KV cache, dokumen, dan panggilan tool. Limit menggabungkan gauge in-flight, window tetap, dan token bucket. Tenant selalu berasal dari principal terautentikasi di konteks.

## Penggunaan

```go
package main

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/identity"
	"github.com/adhitiad/gotorch/src/quota"
)

func main() {
	manager, err := quota.NewManager(quota.Config{
		Default: quota.Budget{Limits: map[quota.Dimension]quota.DimensionLimit{
			quota.DimensionRequests:    {WindowLimit: 100, Window: time.Minute},
			quota.DimensionConcurrency: {MaxInFlight: 8},
		}},
	})
	if err != nil {
		panic(err)
	}
	p := identity.Principal{
		Kind:       identity.PrincipalClient,
		ID:         "key-1",
		TenantID:   "tenant-a",
		AuthMethod: identity.AuthAPIKey,
	}
	ctx, err := identity.WithPrincipal(context.Background(), p)
	if err != nil {
		panic(err)
	}
	res, err := manager.Reserve(ctx, map[quota.Dimension]int64{
		quota.DimensionRequests:    1,
		quota.DimensionConcurrency: 1,
	}, quota.ReserveOptions{IdempotencyKey: "req-1"})
	if err != nil {
		panic(err)
	}
	defer res.Release()
	fmt.Println(manager.Usage("tenant-a").Gauge[quota.DimensionConcurrency]) // 1
}
```

## Kontrak

- Reservasi atomik lintas dimensi: bila satu dimensi melampaui limitnya, tidak ada dimensi yang dibebankan.
- Biaya gauge kembali saat `Release` atau lease kedaluwarsa. Konsumsi window dan token bucket tetap tercatat sampai window berakhir, sehingga retry tidak dapat memutar ulang allowance yang sama.
- Pemakaian ulang idempotency key untuk tenant yang sama mengembalikan reservasi yang sama tanpa membebankan dimensi window/rate lagi; kunci yang sama dengan biaya berbeda atau opsi bypass berbeda ditolak.
- Penolakan mengembalikan `*quota.ExceededError` dengan dimensi, limit, dan panduan retry. Error ini cocok dengan `quota.ErrQuotaExceeded` sekaligus `errs.ErrResourceExhausted`.
- `BypassLimits` (override operator) gagal tertutup: wajib ada authz engine terkonfigurasi yang mengizinkan action override kuota, dan biaya bypass tetap tercatat di `Usage`.
- `WithReservation` melepas reservasi saat fungsi terbungkus kembali, gagal, atau konteks dibatalkan. `ReserveMemory` menggabungkan budget byte memori tenant dengan budget memori global secara transaksional.

## Keterbatasan

- Experimental: scheduler inference menegakkan budget bila quota manager dikonfigurasi dengan principal terautentikasi di konteks; request HTTP gateway masih memakai tenant limiter gateway. Budget default kosong berarti tanpa batas dan harus dipilih operator secara sadar.
- State bersifat in-memory per instans `Manager`. Penegakan satu budget lintas banyak proses memerlukan backend bersama di lapisan integrasi.

## Lihat juga

- [Paket `identity`](identity.md) · [Paket `authz`](authz.md) · [Paket `memory`](memory.md)
