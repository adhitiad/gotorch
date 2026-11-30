# Paket `device`

> Status: `Implemented` (di luar daftar task kanonik P0–P13) · Import: `github.com/adhitiad/gotorch/src/device` · Bahasa API: Indonesia

## Ringkasan

`device` melaporkan informasi perangkat lokal dan memeriksa apakah perangkat memenuhi persyaratan pelatihan. Identifier diekspor dalam bahasa Indonesia (`Deteksi`, `PersyaratanDefault`, `PraPelatihan`) dan harus dipakai apa adanya.

## Pemakaian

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

## Kontrak

- `Deteksi()` mengumpulkan informasi CPU, memori, GPU, dan platform tanpa mengubah konfigurasi sistem.
- `Pemeriksa.Memeriksa` mengembalikan daftar `Pelanggaran`; `Lulus` hanya bernilai true bila tidak ada pelanggaran wajib.
- `PersyaratanDefault`, `PersyaratanModelLatih`, dan `PersyaratanModelLatihBerat` adalah tiga tingkat persyaratan yang dapat dipakai langsung.
- `Penasihat.Sarankan` bersifat informatif dan tidak menjamin perbaikan otomatis.
- `CetakLaporan` menulis ke stdout; gunakan `String()` bila ingin format sendiri.

## Batasan

- Paket ini tidak mengalokasikan perangkat, tidak memilih backend, dan tidak menjalankan komputasi.
- Informasi GPU bersifat pasif; core GoTorch tidak memerlukan GPU.
- Karena tidak memiliki task ID di `docs/TASK.md`, perubahan di sini dicatat sebagai off-task bila diperlukan.

## Lihat juga

- [Paket `platform`](platform.md)
- [Paket `compute`](compute.md)
- [Daftar task](../../TASK.md)
