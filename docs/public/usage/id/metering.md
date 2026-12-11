# Paket `metering`

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/metering`

## Ringkasan

Paket metering mencatat usage event berversi untuk token, waktu model, request, storage, dan pengukuran resource terpilih. Setiap event membawa provenance (measured, estimated, atau derived), sumber, dan interval pengukurannya. Collector mendeduplikasi pengiriman secara idempoten dan memelihara agregat terbatas yang terpisah per provenance.

## Penggunaan

```go
package main

import (
	"context"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/metering"
)

func main() {
	collector, err := metering.NewCollector(metering.Config{})
	if err != nil {
		panic(err)
	}
	start := time.Unix(3600, 0).UTC()
	_, err = collector.Record(context.Background(), metering.Event{
		SchemaVersion: metering.CurrentSchemaVersion,
		EventID:       "evt-1",
		TenantID:      "tenant-a",
		Kind:          metering.KindInputTokens,
		Value:         100,
		Unit:          metering.UnitTokens,
		Provenance:    metering.ProvenanceMeasured,
		Source:        "gateway.router",
		IntervalStart: start,
		IntervalEnd:   start.Add(time.Second),
		OccurredAt:    start.Add(time.Second),
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(collector.Aggregates()[0].Total) // 100
}
```

## Kontrak

- Versi skema selain versi saat ini ditolak. Setiap kind punya satu satuan tetap; satuan yang tidak cocok dan nilai negatif ditolak.
- Pengiriman idempoten per (tenant, event ID): replay identik dilaporkan sebagai duplikat dan tidak pernah dihitung dua kali, sedangkan ID yang sama dengan isi berbeda ditolak sebagai konflik.
- Agregat berkunci tenant, kind, provenance, source, model, dan bucket waktu, sehingga nilai measured, estimated, dan derived tidak pernah menyatu dalam satu total.
- Event yang dipertahankan dan agregat bersifat terbatas. Penggusuran bersifat FIFO dan terhitung di `Stats`; produsen yang membutuhkan jendela dedup lebih lebar harus mengekspor atau mempertahankan ID lebih lama.
- Ekspor hanya memakai tujuan milik aplikasi: interface `Exporter`, exporter JSON Lines ke `io.Writer`, dan penulisan JSONL agregat secara langsung. Tidak ada payment processor atau vendor billing yang terlibat.

## Keterbatasan

- Experimental: produsen gateway, inference, dan quota belum di-wire; paket ini menyediakan kontrak event, collector, dan exporter.
- State bersifat in-memory dan terbatas. Penyimpanan persisten dan jaminan pengiriman lintas proses adalah tanggung jawab aplikasi melalui exporternya.

## Lihat juga

- [Paket `identity`](identity.md) · [Paket `quota`](quota.md) · [Paket `observability`](observability.md)
