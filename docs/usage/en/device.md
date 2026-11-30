# `device` package

> Status: `Implemented (outside the canonical P0–P13 task list)` · Import: `github.com/adhitiad/gotorch/src/device` · API language: Indonesian

## Summary

`device` reports local device information and checks whether the device meets training requirements. Identifiers are exported in Indonesian (`Deteksi`, `PersyaratanDefault`, `PraPelatihan`) and must be used as-is.

## Usage

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/device"
)

func main() {
	info, err := device.Deteksi()
	if err != nil {
		panic(err)
	}
	persyaratan := device.PersyaratanDefault()
	pemeriksa := device.Pemeriksa{}
	penasihat := device.Penasihat{}

	fmt.Println(info.Jenis, info.CPU, info.Memori, info.Platform)
	fmt.Println(pemeriksa.Lulus(info, persyaratan))
	for _, pelanggaran := range pemeriksa.Memeriksa(info, persyaratan) {
		fmt.Println("pelanggaran:", pelanggaran)
	}
	for _, saran := range penasihat.Sarankan(info) {
		fmt.Println("saran:", saran)
	}
	device.CetakLaporan(info, persyaratan)

	if err := device.PeriksaSebelumPelatihan(&info, device.PersyaratanModelLatih()); err != nil {
		fmt.Println("belum memenuhi:", err)
	}
}
```

## Contracts

- `Deteksi()` gathers CPU, memory, GPU, and platform information without changing system configuration.
- `Pemeriksa.Memeriksa` returns a list of `Pelanggaran`; `Lulus` is true only when there are no mandatory violations.
- `PersyaratanDefault`, `PersyaratanModelLatih`, and `PersyaratanModelLatihBerat` are three ready-to-use requirement levels.
- `Penasihat.Sarankan` is informational and does not guarantee automatic fixes.
- `CetakLaporan` writes to stdout; use `String()` if you want your own format.

## Limitations

- This package does not allocate devices, select backends, or run computation.
- GPU information is passive; the GoTorch core does not require a GPU.
- Because it has no task ID in `docs/TASK.md`, changes here are recorded as off-task when needed.

## See also

- [`platform` package](platform.md)
- [`compute` package](compute.md)
- [Task list](../../TASK.md)
