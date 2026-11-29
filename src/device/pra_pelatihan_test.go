package device

import (
	"testing"

	"github.com/adhitiad/gotorch/src/platform"
)

func TestPraPelatihanLulus(t *testing.T) {
	info := InfoPerangkat{
		Jenis:    CPU,
		Platform: platform.Target{OS: "linux", Arch: "amd64"},
		CPU: InfoCPU{
			Inti: 8,
			SIM:  SIMFitur{AVX2: true, AES: true},
		},
		Memori: InfoMemori{TotalBytes: 32 * 1024 * 1024 * 1024},
	}

	persyaratan := PersyaratanModelLatih()
	if err := PraPelatihan(&info, persyaratan); err != nil {
		t.Fatalf("PraPelatihan gagal meskipun memenuhi syarat: %v", err)
	}
}

func TestPraPelatihanGagalKurangRAM(t *testing.T) {
	info := InfoPerangkat{
		Jenis:    CPU,
		Platform: platform.Target{OS: "linux", Arch: "amd64"},
		CPU:      InfoCPU{Inti: 1},
		Memori:   InfoMemori{TotalBytes: 1 * 1024 * 1024 * 1024},
	}

	persyaratan := PersyaratanModelLatih()
	if err := PraPelatihan(&info, persyaratan); err == nil {
		t.Fatal("PraPelatihan harus gagal untuk RAM kurang dari minimum")
	}
}

func TestPersyaratanModelLatih(t *testing.T) {
	p := PersyaratanModelLatih()
	if p.Wajib.MinRAMBytes != 2*1024*1024*1024 {
		t.Fatalf("RAM wajib = %d, want 2 GB", p.Wajib.MinRAMBytes)
	}
	if p.Wajib.MinIntiCPU != 1 {
		t.Fatalf("Inti CPU wajib = %d, want 1", p.Wajib.MinIntiCPU)
	}
	if p.Direkomendasi.MinRAMDirekomendasi != 8*1024*1024*1024 {
		t.Fatalf("RAM direkomendasi = %d, want 8 GB", p.Direkomendasi.MinRAMDirekomendasi)
	}
	if p.Direkomendasi.MinIntiDirekomendasi != 4 {
		t.Fatalf("Inti CPU direkomendasi = %d, want 4", p.Direkomendasi.MinIntiDirekomendasi)
	}
}

func TestPersyaratanModelLatihBerat(t *testing.T) {
	p := PersyaratanModelLatihBerat()
	if p.Wajib.MinRAMBytes != 16*1024*1024*1024 {
		t.Fatalf("RAM wajib berat = %d, want 16 GB", p.Wajib.MinRAMBytes)
	}
	if p.Wajib.MinIntiCPU != 4 {
		t.Fatalf("Inti CPU wajib berat = %d, want 4", p.Wajib.MinIntiCPU)
	}
	if len(p.Wajib.DiperlukanSIM) != 1 || p.Wajib.DiperlukanSIM[0] != "AVX2" {
		t.Fatalf("SIM wajib berat = %v, want [AVX2]", p.Wajib.DiperlukanSIM)
	}
}

func TestCetakLaporan(t *testing.T) {
	info := InfoPerangkat{
		Jenis:    CPU,
		Platform: platform.Target{OS: "windows", Arch: "amd64"},
		CPU: InfoCPU{
			ModelNama: "Intel Core i7-12700K",
			Inti:      12,
			Utas:      20,
			SIM:       SIMFitur{AVX2: true, AES: true},
		},
		Memori: InfoMemori{TotalBytes: 32 * 1024 * 1024 * 1024},
	}

	persyaratan := PersyaratanModelLatih()
	CetakLaporan(info, persyaratan) // harus tidak panic
}

func TestPraPelatihanAlias(t *testing.T) {
	info := InfoPerangkat{
		Jenis:    CPU,
		Platform: platform.Target{OS: "linux", Arch: "amd64"},
		CPU: InfoCPU{
			Inti: 8,
			SIM:  SIMFitur{AVX2: true},
		},
		Memori: InfoMemori{TotalBytes: 16 * 1024 * 1024 * 1024},
	}

	persyaratan := PersyaratanModelLatih()
	if err := PeriksaSebelumPelatihan(&info, persyaratan); err != nil {
		t.Fatalf("PeriksaSebelumPelatihan gagal: %v", err)
	}
}

func TestPraPelatihanPeringatanTetapLulus(t *testing.T) {
	info := InfoPerangkat{
		Jenis:    CPU,
		Platform: platform.Target{OS: "linux", Arch: "amd64"},
		CPU:      InfoCPU{Inti: 2, SIM: SIMFitur{}}, // tanpa AVX2 -> peringatan saja
		Memori:   InfoMemori{TotalBytes: 4 * 1024 * 1024 * 1024},
	}

	persyaratan := PersyaratanModelLatih()
	// RAM 4 GB > 2 GB minimum, inti 2 > 1 minimum, hanya SIM hilang -> peringatan
	if err := PraPelatihan(&info, persyaratan); err != nil {
		t.Fatalf("PraPelatihan harus lulus dengan peringatan: %v", err)
	}
}
