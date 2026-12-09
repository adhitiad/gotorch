# Paket `audit`

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/audit`

## Ringkasan

Paket audit menyimpan audit record keamanan terstruktur dengan hash chain: keputusan otorisasi, penolakan kuota, akses artefak, kegagalan autentikasi, dan tindakan administratif. Retensi bersifat terbatas, integritas dapat diverifikasi atas suffix yang dipertahankan berjangkar pada hash tergusur terakhir, dan ekspor berupa snapshot JSON Lines.

## Penggunaan

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/audit"
	"github.com/adhitiad/gotorch/src/authz"
	"github.com/adhitiad/gotorch/src/identity"
)

func main() {
	ctx := context.Background()
	store, err := audit.NewStore(audit.Config{})
	if err != nil {
		panic(err)
	}
	engine, err := authz.NewEngineWithOptions(authz.Policy{Version: 1, Rules: []authz.Rule{{
		Effect:  authz.EffectAllow,
		Actions: []authz.Action{authz.ActionDocumentRead},
	}}}, authz.EngineOptions{Recorder: store})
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
	_ = engine.Evaluate(p, authz.ActionDocumentRead, res)
	if err := store.Verify(ctx); err != nil {
		panic(err)
	}
	fmt.Println(store.Head().Retained) // 1
}
```

## Kontrak

- Setiap record terantai-hash ke pendahulunya. `Verify` mendeteksi isi yang diubah, record tengah yang dihapus, dan perubahan urutan dalam himpunan yang dipertahankan.
- Retensi adalah ring FIFO terbatas. Hash anchor record tergusur terakhir menjaga suffix yang dipertahankan tetap terverifikasi penuh; ekspor secara berkala sebelum penggusuran melewati kebutuhan retensi Anda.
- Append bersifat idempoten per event ID dalam jendela retensi bila isi replay identik: replay mengembalikan record tersimpan tanpa menduplikatkannya. Memakai ulang event ID dengan isi berbeda ditolak sebagai konflik, bukan diam-diam mengembalikan record lama.
- Record keputusan membawa `DecisionRef` (versi policy, kode alasan, index rule). `ExplainDecision` merendernya menjadi satu kalimat yang hanya memakai teks alasan tetap, tidak pernah nilai request, resource, atau principal.
- `RecordDecision` menyanitasi field action, resource, atau aktor yang tidak valid agar penolakan tetap tercatat. Keputusan lintas tenant difilekan pada tenant resource dengan tenant aktor dipertahankan di details.
- Record tidak pernah memuat prompt, isi dokumen, output tool, secret, atau hash secret. Field detail hanya metadata terbatas.
- Recorder bawaan me-wire keputusan authz, penolakan kuota, dan peristiwa lifecycle credential ke store; audit sink gateway dapat dijembatani dengan `GatewayAuditSink`.

## Keterbatasan

- Experimental: state bersifat in-memory dan terbatas. Persistensi tahan lama, penandatanganan dengan kunci yang dipegang, dan penjangkaran eksternal kepala hash adalah tanggung jawab aplikasi melalui ekspor.
- Hash chain saja tidak dapat mendeteksi pemotongan ekor; bandingkan `Head` dengan anchor ekspor terakhir Anda secara terjadwal.

## Lihat juga

- [Paket `authz`](authz.md) · [Paket `quota`](quota.md) · [Paket `credential`](credential.md) · [Paket `metering`](metering.md)
