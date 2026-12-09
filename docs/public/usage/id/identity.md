# Paket `identity`

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/identity`

## Ringkasan

Paket identity mendefinisikan kontrak identitas terpercaya untuk multi-tenant governance : `TenantID`, `Principal`, `ServiceIdentity`, `ResourceOwner`, dan `RequestContext`, plus propagasi tervalidasi lewat `context.Context`. Paket ini tidak melakukan autentikasi sendiri; nilai wajib dibuat oleh batas autentikasi terpercaya.

## Penggunaan

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/identity"
)

func main() {
	ctx := context.Background()
	p := identity.Principal{
		Kind:       identity.PrincipalClient,
		ID:         "key-1",
		TenantID:   "tenant-a",
		Roles:      []identity.Role{identity.RoleReader},
		AuthMethod: identity.AuthAPIKey,
	}
	ctx, err := identity.WithPrincipal(ctx, p)
	if err != nil {
		panic(err)
	}
	got, err := identity.RequirePrincipal(ctx)
	if err != nil {
		panic(err)
	}
	fmt.Println(got.ID, got.TenantID) // key-1 tenant-a
}
```

## Kontrak

- Principal hanya boleh dibuat batas terpercaya: authenticator credential, peer terverifikasi, atau kode aplikasi in-process tepercaya. Identitas tidak pernah diambil dari body request, header yang belum terautentikasi, isi dokumen, atau output model.
- `TenantID` wajib untuk semua jenis principal kecuali `PrincipalLocal`, yang tenant kosongnya tidak cocok dengan resource tenant mana pun kecuali policy secara eksplisit mengizinkan akses lintas tenant.
- Identifier terbatas (128 byte, 256 untuk ID worker/run), wajib UTF-8 valid, dan tidak boleh memuat karakter kontrol atau spasi tepi.
- `WithPrincipal` dan `WithRequestContext` memvalidasi saat insert dan menyimpan salinan. `RequirePrincipal` mengembalikan `errs.ErrUnauthenticated` bila tidak ada principal valid.
- `ResourceOwner` selalu menamai tepat satu tenant, plus principal atau service pemilik bila diketahui.

## Keterbatasan

- Experimental: boundary gateway, registry, RAG, workflow, scheduler inference, generation, dan routing gateway menegakkan tipe ini bila principal terautentikasi hadir; tanpanya, mode lokal in-process mempertahankan perilaku lama.
- Tidak ada penyimpanan credential, rotasi, atau store revokasi. Field expiry hanya mencatat batas.

## Lihat juga

- [Paket `authz`](authz.md) · [Paket `errs`](errs.md)
