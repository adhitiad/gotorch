# Executable `cmd/inference`

> Status: `Implemented` · Path: `cmd/inference/main.go` · Fase: P8

## Ringkasan

Contoh inferensi Go-only dengan MLP kecil: `Linear(4,8) -> ReLU -> Linear(8,1)`. Model dibangun dengan bobot deterministik dari seed `42`; tidak ada Python, CGo, atau file bobot eksternal.

## Pemakaian

```bash
go run ./cmd/inference
```

Contoh potongan kode yang dipakai untuk menyusun model:

```go
type mlp struct {
	*nn.ModuleBase
	fc1  *nn.Linear
	relu *nn.Activation
	fc2  *nn.Linear
}

func newMLP(rngSeed int64) (*mlp, error) {
	base, err := nn.NewModule("mlp")
	if err != nil {
		return nil, err
	}
	rng := nn.NewRNG(rngSeed)
	fc1, err := nn.NewLinear("fc1", nn.LinearConfig{In: 4, Out: 8, DType: dtype.Float32, Bias: true, RNG: rng})
	if err != nil {
		return nil, err
	}
	relu, err := nn.NewReLU("relu")
	if err != nil {
		return nil, err
	}
	fc2, err := nn.NewLinear("fc2", nn.LinearConfig{In: 8, Out: 1, DType: dtype.Float32, Bias: true, RNG: rng})
	if err != nil {
		return nil, err
	}
	if err := base.RegisterModule(fc1); err != nil {
		return nil, err
	}
	if err := base.RegisterModule(relu); err != nil {
		return nil, err
	}
	if err := base.RegisterModule(fc2); err != nil {
		return nil, err
	}
	return &mlp{ModuleBase: base, fc1: fc1, relu: relu, fc2: fc2}, nil
}
```

## Kontrak

- Input berupa tensor `Float32` berbentuk `[2, 4]` (dua sampel, empat fitur).
- `nn.RegisterOperations(tape)` wajib dipanggil sebelum forward agar layer dapat merekam operasi diferensial.
- `tape.NewVariable(inputTensor, false)` menandakan input tidak memerlukan gradien.
- Hasil cetak mencakup bentuk output dan nilai prediksi; keduanya deterministik untuk seed yang sama.

## Batasan

- Contoh ini tidak memakai `src/inference.Session`; ia menunjukkan wiring model secara langsung.
- Tidak ada tokenizer, loader checkpoint, atau serving konkuren.
- Bobot tidak disimpan ke disk; setiap eksekusi menginisialisasi ulang dari seed.

## Lihat juga

- [Paket `inference`](inference.md)
- [Paket `nn`](nn.md)
- [Paket `autograd`](autograd.md)
