# Paket `credential`

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/credential`

## Ringkasan

Paket credential menyediakan credential scoped dan credential provider untuk API key klien, token service/worker, dan secret tool. Provider statis in-memory menerbitkan, mengautentikasi, merotasi, dan mencabut credential; secret manager eksternal terhubung melalui interface `Provider`.

## Penggunaan

```go
package main

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/credential"
)

func main() {
	ctx := context.Background()
	provider, err := credential.NewStaticProvider(credential.Config{})
	if err != nil {
		panic(err)
	}
	issued, err := provider.Issue(ctx, credential.IssueRequest{
		TenantID:  "tenant-a",
		SubjectID: "worker-svc",
		Kind:      credential.KindService,
		WorkerID:  "worker-1",
		Actions:   []authz.Action{authz.ActionToolInvoke},
		TTL:       time.Hour,
	})
	if err != nil {
		panic(err)
	}
	auth, err := provider.Authenticate(ctx, issued.Secret())
	if err != nil {
		panic(err)
	}
	fmt.Println(auth.Principal.ID) // worker-svc
}
```

## Kontrak

- Hanya hash SHA-256 dari secret yang disimpan. Perbandingan bersifat konstan-waktu atas semua credential terdaftar, termasuk secret sebelumnya selama jendela overlap rotasi.
- Credential yang dicabut, kedaluwarsa, dan belum berlaku ditolak dengan sentinel berbeda yang juga membungkus `errs.ErrUnauthenticated`; pesan error tidak pernah memuat secret yang disajikan.
- Rotasi menerbitkan secret baru sementara secret lama tetap valid selama overlap yang dikonfigurasi (`ViaPreviousSecret` menandai autentikasi tersebut). Credential yang dicabut atau kedaluwarsa tidak dapat dirotasi.
- Scope bersifat least-privilege: credential service membawa action authz eksplisit, credential tool terikat pada satu nama tool dan secret scope eksplisit, dan daftar action kosong tidak memberikan action apa pun melalui paket ini.
- Secret hasil penerbitan direduksi di `String`, `GoString`, dan encoding JSON. Metadata credential tidak pernah memuat secret atau hash dan aman dicatat serta diserialisasi.
- Secret manager eksternal adalah adapter opsional di belakang interface `Provider`. Paket ini tidak memerlukan SDK vendor atau panggilan jaringan.

## Keterbatasan

- Experimental: provider statis bersifat in-memory per proses dan tidak memiliki persistensi sendiri.
- Store client key dan worker token gateway belum diadopsi; perilakunya tetap memakai rotasi dan expiry yang sudah ada sampai di-wire ke paket ini.

## Lihat juga

- [Paket `identity`](identity.md) · [Paket `authz`](authz.md) · [Paket `hub`](hub.md)
