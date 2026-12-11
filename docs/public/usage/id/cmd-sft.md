# Executable `cmd/sft`

> Status: `Implemented` · Path: `cmd/sft/main.go`

## Ringkasan

Contoh supervised fine-tuning (SFT) manual dengan model kecil, loss MSE, dan SGD. Dataset adalah fixture deterministik di dalam kode; tidak ada file atau jaringan yang dibaca.

## Pemakaian

```bash
go run ./cmd/sft
```
Alur utama yang dicontohkan:

```go
tape := autograd.NewTape()
defer tape.Close()

ctx, err := nn.NewContext(tape)
if err != nil {
	return err
}
if err := nn.RegisterOperations(tape); err != nil {
	return err
}

optimizer, err := optim.NewSGD(optim.SGDConfig{LearningRate: 0.01})
if err != nil {
	return err
}
defer optimizer.Close()
```

## Kontrak

- Setiap sampel forward dengan `requiresGrad = true` pada input, lalu loss dihitung dengan `nn.NewMSELoss`.
- `tape.Backward` diikuti `optimizer.Step(ctx, optim.Parameters(model))`.
- `tape.ZeroGrad` dipanggil antar langkah agar gradien tidak terakumulasi lintas batch.
- `fmt.Printf` pada akhir epoch menampilkan `avg_loss`; keluaran deterministik untuk fixture yang sama.

## Batasan

- Ini bukan `training.SFTTrainer`; contoh ini menulis loop manual untuk memperlihatkan kontrak autograd.
- Tidak ada checkpoint, early stopping, gradient clipping, atau mixed precision.
- Dataset bersifat sintetis dan tidak mewakili format instruksi yang dipublikasikan.

## Lihat juga

- [Paket `training`](training.md)
- [Paket `optim`](optim.md)
- [Contoh `cmd/dpo`](cmd-dpo.md)
