# Executable `cmd/dpo`

> Status: `Implemented` · Path: `cmd/dpo/main.go` · Fase: P8

## Ringkasan

Contoh Direct Preference Optimization (DPO) manual dengan policy model dan reference model. Pasangan `chosen`/`rejected` berupa fixture deterministik; loss dihitung dengan beta yang tetap.

## Pemakaian

```bash
go run ./cmd/dpo
```

Bentuk data yang dipakai:

```go
type pair struct {
	chosen   []int64
	rejected []int64
}

samples := []pair{
	{[]int64{1, 2, 3}, []int64{4, 5}},
	{[]int64{6, 7}, []int64{8, 9}},
}
```

## Kontrak

- Policy dan reference model dibangun dengan arsitektur yang sama; reference tidak diperbarui oleh optimizer.
- Untuk setiap pasangan, dihitung logits policy/reference pada `chosen` dan `rejected`, lalu loss DPO dengan `beta`.
- Gradien hanya mengalir ke policy; `optimizer.Step` memakai parameter policy.
- Output akhir menampilkan rata-rata loss per epoch dan nilai `beta`, deterministik untuk fixture yang sama.

## Batasan

- Ini adalah demonstrasi numerik dengan tensor kecil, bukan `training.DPOTrainer` dan bukan model bahasa.
- Tidak ada tokenizer, dataset JSONL, checkpoint, atau evaluasi preferensi nyata.
- Kontrak `training.DPOSample` tidak dipakai di executable ini.

## Lihat juga

- [Paket `training`](training.md)
- [Paket `data`](data.md)
- [Contoh `cmd/sft`](cmd-sft.md)
