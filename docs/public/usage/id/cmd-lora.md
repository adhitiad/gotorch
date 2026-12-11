# Executable `cmd/lora`

> Status: `Implemented` · Path: `cmd/lora/main.go`

## Ringkasan

Contoh pembekuan bobot dasar dan pelatihan adapter LoRA pada layer linear. Menampilkan jumlah parameter trainable, loss, dan hasil forward setelah adapter dipakai.

## Pemakaian

```bash
go run ./cmd/lora
```
Potongan kode inti:

```go
if err := peft.Freeze(base); err != nil {
	return err
}
adapter, err := peft.NewAdapter("adapter")
if err != nil {
	return err
}
lora, err := adapter.WrapLinear("lora_fc", base, peft.LoRAConfig{
	Rank: 1, Alpha: 2.0, DType: dtype.Float32, RNG: rand.New(rand.NewSource(7)),
})
if err != nil {
	return err
}
trainable, err := peft.TrainableParameters(adapter)
if err != nil {
	return err
}
fmt.Println("trainable:", len(trainable), "merged:", lora.IsMerged())
```

## Kontrak

- `peft.Freeze` mengubah `RequiresGrad` pada parameter base menjadi false.
- `TrainableParameters` menghitung hanya parameter yang masih memerlukan gradien, yaitu adapter.
- `adapter.WrapLinear` menggantikan pemanggilan layer base dengan `LoRALinear`.
- `Merge`/`Unmerge` tersedia tetapi tidak dipanggil dalam contoh ini; campuran bobot dapat diuji lewat `IsMerged`.

## Batasan

- Contoh tidak menyimpan state adapter ke disk dan tidak memakai `training.SFTTrainer`; training LoRA model-backed dan file adapter mandiri adalah API library (`training.NewLoadedModelRecipeWithAdapter`, `peft.SaveAdapterFile`), bukan flag pada executable ini.
- Tidak ada integrasi QLoRA di executable ini; lihat `src/quantization.QLoRALayer`.
- Loss dan output bergantung pada seed tetap, bukan data nyata.

## Lihat juga

- [Paket `peft`](peft.md)
- [Paket `quantization`](quantization.md)
- [Contoh `cmd/sft`](cmd-sft.md)
