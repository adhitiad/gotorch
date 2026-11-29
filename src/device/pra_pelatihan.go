// Package device menyediakan deteksi perangkat keras, spesifikasi
// minimum/wajib, dan rekomendasi perangkat untuk GoTorch.
package device

import (
	"fmt"
	"strings"
)

// PraPelatihan menjalankan deteksi perangkat, membandingkannya dengan
// spesifikasi model, dan mencetak laporan ke layar agar pengguna memahami
// apakah perangkatnya memenuhi persyaratan sebelum pelatihan dimulai.
//
// Jika info tidak nil, ia digunakan sebagai alat deteksi perangkat.
// Jika info nil, Deteksi() dipanggil untuk mendeteksi perangkat aktual.
//
// Jika ada pelanggaran tingkat kesalahan, fungsi mengembalikan error agar
// pemanggil (misalnya Trainer) dapat membatalkan pelatihan.
// Jika hanya peringatan, pelatihan tetap dianjurkan tetapi dicetak peringatan.
func PraPelatihan(info *InfoPerangkat, persyaratan Persyaratan) error {
	if info == nil {
		deteksi, err := Deteksi()
		if err != nil {
			return fmt.Errorf("deteksi perangkat gagal: %w", err)
		}
		info = &deteksi
	}

	CetakLaporan(*info, persyaratan)

	pemeriksa := Pemeriksa{}
	pelanggaran := pemeriksa.Memeriksa(*info, persyaratan)

	for _, p := range pelanggaran {
		if p.Tingkat == TingkatKesalahan {
			return fmt.Errorf("perangkat tidak memenuhi syarat wajib: %s", p.Pesan)
		}
	}
	return nil
}

// PeriksaSebelumPelatihan adalah alias untuk PraPelatihan dengan nama lebih
// pendek, berguna saat dipakai langsung dalam kode pelatihan.
func PeriksaSebelumPelatihan(info *InfoPerangkat, persyaratan Persyaratan) error {
	return PraPelatihan(info, persyaratan)
}

// CetakLaporan mencetak ringkasan perangkat, status pemenuhan spesifikasi,
// dan saran perbaikan ke layar (stdout).
func CetakLaporan(info InfoPerangkat, persyaratan Persyaratan) {
	fmt.Println("========================================")
	fmt.Println("LAPORAN PERANGKAT SEBELUM PELATIHAN")
	fmt.Println("========================================")
	fmt.Println()
	fmt.Printf("Jenis perangkat : %s\n", info.Jenis)
	fmt.Printf("Platform        : %s / %s\n", info.Platform.OS, info.Platform.Arch)
	fmt.Printf("Prosesor        : %s\n", info.CPU.ModelNama)
	fmt.Printf("Inti CPU        : %d\n", info.CPU.Inti)
	fmt.Printf("Utas CPU        : %d\n", info.CPU.Utas)
	fmt.Printf("Memori total    : %d MB\n", info.Memori.TotalBytes/(1024*1024))
	fmt.Printf("Memori tersedia : %d MB\n", info.Memori.TersediaBytes/(1024*1024))

	if len(info.CPU.Fitur) > 0 {
		fmt.Printf("Fitur SIMD      : %s\n", strings.Join(info.CPU.Fitur, ", "))
	} else {
		fmt.Println("Fitur SIMD      : tidak terdeteksi (fallback scalar)")
	}

	if len(info.GPU) > 0 {
		fmt.Println("Akselerator     :")
		for _, g := range info.GPU {
			fmt.Printf("  - %s %s (%d MB)\n", g.Pabrikan, g.Model, g.Memori/(1024*1024))
		}
	} else {
		fmt.Println("Akselerator     : tidak terdeteksi (CPU-only)")
	}
	fmt.Println()

	fmt.Println("--- PERSYARATAN MODEL ---")
	fmt.Printf("RAM wajib       : %d MB\n", persyaratan.Wajib.MinRAMBytes/(1024*1024))
	fmt.Printf("Inti CPU wajib  : %d\n", persyaratan.Wajib.MinIntiCPU)
	if len(persyaratan.Wajib.DiperlukanSIM) > 0 {
		fmt.Printf("SIM wajib       : %s\n", strings.Join(persyaratan.Wajib.DiperlukanSIM, ", "))
	}
	if persyaratan.Direkomendasi.MinRAMDirekomendasi > 0 {
		fmt.Printf("RAM direkom.    : %d MB\n", persyaratan.Direkomendasi.MinRAMDirekomendasi/(1024*1024))
	}
	if persyaratan.Direkomendasi.MinIntiDirekomendasi > 0 {
		fmt.Printf("Inti CPU direk. : %d\n", persyaratan.Direkomendasi.MinIntiDirekomendasi)
	}
	if len(persyaratan.Direkomendasi.DirekomendasikanSIM) > 0 {
		fmt.Printf("SIM direkom.    : %s\n", strings.Join(persyaratan.Direkomendasi.DirekomendasikanSIM, ", "))
	}
	fmt.Println()

	pemeriksa := Pemeriksa{}
	pelanggaran := pemeriksa.Memeriksa(info, persyaratan)

	if len(pelanggaran) == 0 {
		fmt.Println("STATUS          : LULUS (semua syarat wajib terpenuhi)")
	} else {
		adaKesalahan := false
		for _, p := range pelanggaran {
			ikon := "[INFO]"
			if p.Tingkat == TingkatPeringatan {
				ikon = "[PERINGATAN]"
			}
			if p.Tingkat == TingkatKesalahan {
				ikon = "[GAGAL]"
				adaKesalahan = true
			}
			fmt.Printf("%s %s: %s\n", ikon, p.Jenis, p.Pesan)
		}
		if adaKesalahan {
			fmt.Println("\nSTATUS          : GAGAL (perangkat tidak memenuhi syarat wajib)")
		} else {
			fmt.Println("\nSTATUS          : LULUS DENGAN PERINGATAN (pelatihan dapat dilanjutkan)")
		}
	}

	saran := Penasihat{}.Sarankan(info)
	if len(saran) > 0 {
		fmt.Println("\n--- SARAN PENGEMBANGAN ---")
		for _, s := range saran {
			fmt.Printf("[%s] %s\n", s.Prioritas, s.Pesan)
		}
	}

	fmt.Println("========================================")
	fmt.Println()
}

// PersyaratanModelLatih adalah spesifikasi default untuk pelatihan model
// kecil hingga menengah di GoTorch.
func PersyaratanModelLatih() Persyaratan {
	return Persyaratan{
		Wajib: Spesifikasi{
			MinRAMBytes:   2 * 1024 * 1024 * 1024, // 2 GB
			MinIntiCPU:    1,
			DiperlukanSIM: nil,
		},
		Direkomendasi: Spesifikasi{
			MinRAMDirekomendasi:  8 * 1024 * 1024 * 1024, // 8 GB
			MinIntiDirekomendasi: 4,
			DirekomendasikanSIM:  []string{"AVX2", "ASIMD"},
		},
	}
}

// PersyaratanModelLatihBerat adalah spesifikasi untuk pelatihan model besar
// (misalnya transformer dengan banyak parameter).
func PersyaratanModelLatihBerat() Persyaratan {
	return Persyaratan{
		Wajib: Spesifikasi{
			MinRAMBytes:   16 * 1024 * 1024 * 1024, // 16 GB
			MinIntiCPU:    4,
			DiperlukanSIM: []string{"AVX2"},
		},
		Direkomendasi: Spesifikasi{
			MinRAMDirekomendasi:  32 * 1024 * 1024 * 1024, // 32 GB
			MinIntiDirekomendasi: 8,
			DirekomendasikanSIM:  []string{"AVX2", "AVX512"},
		},
	}
}
