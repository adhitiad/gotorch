// Package device menyediakan deteksi perangkat keras, spesifikasi
// minimum/wajib, dan rekomendasi perangkat untuk GoTorch.
package device

import (
	"fmt"
	"sort"
	"strings"
)

// Spesifikasi mendefinisikan syarat perangkat untuk satu aspek.
type Spesifikasi struct {
	MinRAMBytes          int64
	MinIntiCPU           int
	DiperlukanSIM        []string // SIM wajib, misal ["AVX2"]
	DirekomendasikanSIM  []string // SIM direkomendasikan, misal ["AVX2", "AES"]
	MinRAMDirekomendasi  int64
	MinIntiDirekomendasi int
}

// Persyaratan mengombinasikan spesifikasi wajib dan direkomendasikan.
type Persyaratan struct {
	Wajib         Spesifikasi
	Direkomendasi Spesifikasi
}

// TingkatPelanggaran menunjukkan seberapa parah pelanggaran spesifikasi.
type TingkatPelanggaran uint8

const (
	// TingkatInfo adalah catatan informatif, tidak ada tindakan diperlukan.
	TingkatInfo TingkatPelanggaran = iota
	// TingkatPeringatan adalah saran untuk meningkatkan performa.
	TingkatPeringatan
	// TingkatKesalahan adalah pelanggaran syarat wajib; operasi mungkin gagal.
	TingkatKesalahan
)

// String mengembalikan nama kanonik tingkat pelanggaran.
func (t TingkatPelanggaran) String() string {
	switch t {
	case TingkatInfo:
		return "info"
	case TingkatPeringatan:
		return "peringatan"
	case TingkatKesalahan:
		return "kesalahan"
	default:
		return fmt.Sprintf("tingkat(%d)", t)
	}
}

// Pelanggaran adalah satu pelanggaran spesifikasi perangkat.
type Pelanggaran struct {
	Jenis   string
	Pesan   string
	Tingkat TingkatPelanggaran
}

// Pemeriksa memvalidasi apakah perangkat memenuhi persyaratan.
type Pemeriksa struct{}

// Memeriksa memeriksa perangkat terhadap persyaratan dan mengembalikan
// daftar pelanggaran yang diurutkan oleh tingkat keparahan.
func (p Pemeriksa) Memeriksa(info InfoPerangkat, persyaratan Persyaratan) []Pelanggaran {
	var hasil []Pelanggaran

	// Cek RAM wajib.
	if persyaratan.Wajib.MinRAMBytes > 0 && info.Memori.TotalBytes < persyaratan.Wajib.MinRAMBytes {
		hasil = append(hasil, Pelanggaran{
			Jenis: "memori",
			Pesan: fmt.Sprintf("memori total %d MB kurang dari minimum wajib %d MB",
				info.Memori.TotalBytes/(1024*1024), persyaratan.Wajib.MinRAMBytes/(1024*1024)),
			Tingkat: TingkatKesalahan,
		})
	}

	// Cek CPU inti wajib.
	if persyaratan.Wajib.MinIntiCPU > 0 && info.CPU.Inti < persyaratan.Wajib.MinIntiCPU {
		hasil = append(hasil, Pelanggaran{
			Jenis: "cpu",
			Pesan: fmt.Sprintf("%d inti CPU kurang dari minimum wajib %d inti",
				info.CPU.Inti, persyaratan.Wajib.MinIntiCPU),
			Tingkat: TingkatKesalahan,
		})
	}

	// Cek SIM wajib.
	for _, wajib := range persyaratan.Wajib.DiperlukanSIM {
		if !info.CPU.SIM.Memiliki(wajib) {
			hasil = append(hasil, Pelanggaran{
				Jenis:   "simd",
				Pesan:   fmt.Sprintf("instruksi SIMD %s wajib tetapi tidak didukung", wajib),
				Tingkat: TingkatKesalahan,
			})
		}
	}

	// Cek RAM direkomendasikan.
	if persyaratan.Direkomendasi.MinRAMDirekomendasi > 0 && info.Memori.TotalBytes < persyaratan.Direkomendasi.MinRAMDirekomendasi {
		hasil = append(hasil, Pelanggaran{
			Jenis: "memori",
			Pesan: fmt.Sprintf("memori total %d MB di bawah rekomendasi %d MB",
				info.Memori.TotalBytes/(1024*1024), persyaratan.Direkomendasi.MinRAMDirekomendasi/(1024*1024)),
			Tingkat: TingkatPeringatan,
		})
	}

	// Cek CPU inti direkomendasikan.
	if persyaratan.Direkomendasi.MinIntiDirekomendasi > 0 && info.CPU.Inti < persyaratan.Direkomendasi.MinIntiDirekomendasi {
		hasil = append(hasil, Pelanggaran{
			Jenis: "cpu",
			Pesan: fmt.Sprintf("%d inti CPU di bawah rekomendasi %d inti",
				info.CPU.Inti, persyaratan.Direkomendasi.MinIntiDirekomendasi),
			Tingkat: TingkatPeringatan,
		})
	}

	// Cek SIM direkomendasikan.
	for _, direkom := range persyaratan.Direkomendasi.DirekomendasikanSIM {
		if !info.CPU.SIM.Memiliki(direkom) {
			hasil = append(hasil, Pelanggaran{
				Jenis:   "simd",
				Pesan:   fmt.Sprintf("instruksi SIMD %s direkomendasikan tetapi tidak didukung", direkom),
				Tingkat: TingkatPeringatan,
			})
		}
	}

	sort.Slice(hasil, func(i, j int) bool {
		return hasil[i].Tingkat > hasil[j].Tingkat
	})
	return hasil
}

// Lulus melaporkan apakah tidak ada pelanggaran tingkat kesalahan.
func (p Pemeriksa) Lulus(info InfoPerangkat, persyaratan Persyaratan) bool {
	for _, pelanggaran := range p.Memeriksa(info, persyaratan) {
		if pelanggaran.Tingkat == TingkatKesalahan {
			return false
		}
	}
	return true
}

// Memiliki melaporkan apakah instruksi SIM didukung oleh prosesor.
func (s SIMFitur) Memiliki(nama string) bool {
	switch nama {
	case "AVX2":
		return s.AVX2
	case "ASIMD":
		return s.ASIMD
	case "AES":
		return s.AES
	default:
		return false
	}
}

// Penasihat memberikan rekomendasi spesifikasi berdasarkan perangkat saat ini.
type Penasihat struct{}

// Saran adalah satu rekomendasi untuk meningkatkan kompatibilitas atau performa.
type Saran struct {
	Jenis     string
	Pesan     string
	Prioritas PrioritasSaran
}

// PrioritasSaran menunjukkan segera tindakan disarankan.
type PrioritasSaran uint8

const (
	// PrioritasRendah adalah saran opsional.
	PrioritasRendah PrioritasSaran = iota
	// PrioritasSedang adalah saran yang meningkatkan pengalaman pengguna.
	PrioritasSedang
	// PrioritasTinggi adalah saran yang sangat disarankan.
	PrioritasTinggi
)

// String mengembalikan nama kanonik prioritas saran.
func (p PrioritasSaran) String() string {
	switch p {
	case PrioritasRendah:
		return "rendah"
	case PrioritasSedang:
		return "sedang"
	case PrioritasTinggi:
		return "tinggi"
	default:
		return fmt.Sprintf("prioritas(%d)", p)
	}
}

// Sarankan mengembalikan daftar rekomendasi untuk perangkat.
func (p Penasihat) Sarankan(info InfoPerangkat) []Saran {
	var saran []Saran

	// Saran SIMD.
	if info.Platform.Arch == "amd64" && !info.CPU.SIM.AVX2 {
		saran = append(saran, Saran{
			Jenis:     "simd",
			Pesan:     "AVX2 tidak terdeteksi; komputasi akan menggunakan fallback scalar yang lebih lambat",
			Prioritas: PrioritasTinggi,
		})
	}
	if info.Platform.Arch == "arm64" && !info.CPU.SIM.ASIMD {
		saran = append(saran, Saran{
			Jenis:     "simd",
			Pesan:     "ASIMD tidak terdeteksi; komputasi akan menggunakan fallback scalar yang lebih lambat",
			Prioritas: PrioritasTinggi,
		})
	}

	// Saran memori.
	if info.Memori.TotalBytes > 0 && info.Memori.TotalBytes < 4*1024*1024*1024 {
		saran = append(saran, Saran{
			Jenis:     "memori",
			Pesan:     "memori kurang dari 4 GB; pertimbangkan peningkatan untuk pelatihan model besar",
			Prioritas: PrioritasSedang,
		})
	}
	if info.Memori.TotalBytes > 0 && info.Memori.TotalBytes < 8*1024*1024*1024 {
		saran = append(saran, Saran{
			Jenis:     "memori",
			Pesan:     "memori kurang dari 8 GB; ideal untuk pelatihan model menengah",
			Prioritas: PrioritasRendah,
		})
	}

	// Saran CPU inti.
	if info.CPU.Inti < 2 {
		saran = append(saran, Saran{
			Jenis:     "cpu",
			Pesan:     "hanya 1 inti CPU terdeteksi; paralelisme akan terbatas",
			Prioritas: PrioritasSedang,
		})
	}

	// Saran GPU.
	if len(info.GPU) == 0 {
		saran = append(saran, Saran{
			Jenis:     "akselerator",
			Pesan:     "tidak ada GPU/TPU/NPU terdeteksi; GoTorch berjalan di CPU (dukungan akselerator adalah opsi masa depan)",
			Prioritas: PrioritasRendah,
		})
	} else {
		tipeAkselerator := make([]string, 0, len(info.GPU))
		for _, g := range info.GPU {
			tipeAkselerator = append(tipeAkselerator, g.Pabrikan)
		}
		saran = append(saran, Saran{
			Jenis:     "akselerator",
			Pesan:     fmt.Sprintf("akselerator terdeteksi: %s; verifikasi kompatibilitas dengan backend GoTorch", strings.Join(tipeAkselerator, ", ")),
			Prioritas: PrioritasRendah,
		})
	}

	return saran
}

// PersyaratanDefault mengembalikan persyaratan default untuk GoTorch.
func PersyaratanDefault() Persyaratan {
	return Persyaratan{
		Wajib: Spesifikasi{
			MinRAMBytes: 2 * 1024 * 1024 * 1024, // 2 GB
			MinIntiCPU:  1,
		},
		Direkomendasi: Spesifikasi{
			MinRAMDirekomendasi:  8 * 1024 * 1024 * 1024, // 8 GB
			MinIntiDirekomendasi: 4,
			DirekomendasikanSIM:  []string{"AVX2", "ASIMD"},
		},
	}
}
