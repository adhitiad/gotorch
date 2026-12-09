# Paket `authz`

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/authz`

## Ringkasan

Paket authz mengevaluasi policy otorisasi berversi dan deny-by-default atas action dan resource bertipe . Paket ini menggabungkan nilai `identity.Principal` dengan nilai `Resource` yang membawa owner tenant, menerapkan rule berbasis role dan atribut, dan menambahkan decision cache terbatas dengan invalidasi eksplisit.

## Penggunaan

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/identity"
)

func main() {
	engine, err := authz.NewEngine(authz.Policy{
		Version: 1,
		Rules: []authz.Rule{{
			Effect:  authz.EffectAllow,
			Actions: []authz.Action{authz.ActionDocumentRead},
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
	res := authz.Resource{
		Kind:  authz.ResourceDocument,
		ID:    "doc-1",
		Owner: identity.ResourceOwner{TenantID: "tenant-a"},
	}
	fmt.Println(engine.Evaluate(p, authz.ActionDocumentRead, res).Allowed) // true
}
```

## Kontrak

- Deny secara default: tanpa rule allow yang cocok berarti ditolak. Rule deny yang cocok selalu menang atas rule allow mana pun.
- Gerbang lintas tenant: rule tidak pernah cocok untuk principal yang tenantnya berbeda dari tenant resource owner, kecuali rule menetapkan `CrossTenant: true` secara eksplisit.
- Principal kedaluwarsa atau tidak terautentikasi ditolak sebelum rule mana pun berjalan. Action dan resource tidak valid ditolak dengan kode alasan stabil.
- `UpdatePolicy` mengganti snapshot policy secara atomik dan mengosongkan decision cache. `InvalidateTenant` menghapus keputusan cache satu tenant.
- Output model tidak dapat menambah capability: evaluasi tidak menerima izin dari pemanggil selain principal terautentikasi itu sendiri, dan atribut resource tidak dapat memberi principal role yang tidak dimilikinya.
- `AuthorizeContext` membaca principal dari konteks dengan `identity.RequirePrincipal`; panggil ini sebelum membaca data terproteksi atau mengalokasikan resource mahal.

## Keterbatasan

- Experimental: baru evaluasi. Quota manager memakainya untuk override operator; wiring policy per-endpoint HTTP masih pekerjaan lanjutan.
- Policy adalah nilai in-memory. Format file, penandatanganan, dan distribusi dokumen policy bukan bagian paket ini.
- Tidak ada kuota, akuntansi penggunaan, atau audit sink.

## Lihat juga

- [Paket `identity`](identity.md) · [Paket `errs`](errs.md)
