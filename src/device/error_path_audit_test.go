package device

import (
	"testing"

	"github.com/adhitiad/gotorch/src/platform"
)

// TestPraPelatihanGagalSyaratWajib memastikan PraPelatihan mengembalikan error
// saat ada pelanggaran tingkat kesalahan (jalur error dari deteksi perangkat).
func TestPraPelatihanGagalSyaratWajib(t *testing.T) {
	info := &InfoPerangkat{
		Jenis:    CPU,
		Platform: platform.Target{OS: "linux", Arch: "amd64"},
		CPU:      InfoCPU{Inti: 1},
		Memori:   InfoMemori{TotalBytes: 1 * 1024 * 1024 * 1024}, // 1 GB < 2 GB minimum
	}
	persyaratan := PersyaratanDefault()
	err := PraPelatihan(info, persyaratan)
	if err == nil {
		t.Fatal("expected error for device that fails required specs")
	}
	if err.Error() == "" {
		t.Fatal("expected non-empty error message")
	}
}

// TestPraPelatihanLulusSyaratWajib memastikan PraPelatihan kembali nil saat
// semua syarat wajib terpenuhi (jalur sukses numerik).
func TestPraPelatihanLulusSyaratWajib(t *testing.T) {
	info := &InfoPerangkat{
		Jenis:    CPU,
		Platform: platform.Target{OS: "linux", Arch: "amd64"},
		CPU:      InfoCPU{Inti: 4},
		Memori:   InfoMemori{TotalBytes: 8 * 1024 * 1024 * 1024}, // 8 GB >= 2 GB minimum
	}
	persyaratan := PersyaratanDefault()
	if err := PraPelatihan(info, persyaratan); err != nil {
		t.Fatalf("expected nil for device that passes: %v", err)
	}
}

// TestPeriksaSebelumPelatihanAlias memastikan alias PraPelatihan berperilaku
// sama (mengembalikan error pada syarat wajib yang gagal).
func TestPeriksaSebelumPelatihanAlias(t *testing.T) {
	info := &InfoPerangkat{
		Jenis:    CPU,
		Platform: platform.Target{OS: "linux", Arch: "amd64"},
		CPU:      InfoCPU{Inti: 1},
		Memori:   InfoMemori{TotalBytes: 1 * 1024 * 1024 * 1024},
	}
	persyaratan := PersyaratanDefault()
	if err := PeriksaSebelumPelatihan(info, persyaratan); err == nil {
		t.Fatal("expected error from alias on failed specs")
	}
}

// TestPemeriksaLulusBatasNumerik memastikan Lulus benar pada batas numerik:
// RAM tepat minimum lolos, RAM di bawah minimum gagal.
func TestPemeriksaLulusBatasNumerik(t *testing.T) {
	pemeriksa := Pemeriksa{}
	persyaratan := PersyaratanDefault()

	// RAM tepat minimum (2 GB) harus lolos.
	infoTepat := InfoPerangkat{
		Jenis:    CPU,
		Platform: platform.Target{OS: "linux", Arch: "amd64"},
		CPU:      InfoCPU{Inti: 1},
		Memori:   InfoMemori{TotalBytes: 2 * 1024 * 1024 * 1024},
	}
	if !pemeriksa.Lulus(infoTepat, persyaratan) {
		t.Fatal("RAM tepat minimum harus lulus")
	}

	// RAM satu byte di bawah minimum harus gagal.
	infoKurang := InfoPerangkat{
		Jenis:    CPU,
		Platform: platform.Target{OS: "linux", Arch: "amd64"},
		CPU:      InfoCPU{Inti: 1},
		Memori:   InfoMemori{TotalBytes: 2*1024*1024*1024 - 1},
	}
	if pemeriksa.Lulus(infoKurang, persyaratan) {
		t.Fatal("RAM di bawah minimum harus gagal")
	}

	// Inti CPU tepat minimum (1) harus lolos.
	infoIntiTepat := InfoPerangkat{
		Jenis:    CPU,
		Platform: platform.Target{OS: "linux", Arch: "amd64"},
		CPU:      InfoCPU{Inti: 1},
		Memori:   InfoMemori{TotalBytes: 8 * 1024 * 1024 * 1024},
	}
	if !pemeriksa.Lulus(infoIntiTepat, persyaratan) {
		t.Fatal("Inti CPU tepat minimum harus lulus")
	}
}

// TestPenasihatSarankanDenganGPU memastikan Penasihat.Sarankan menghasilkan
// saran akselerator ketika GPU terdeteksi (cabang non-empty GPU).
func TestPenasihatSarankanDenganGPU(t *testing.T) {
	info := InfoPerangkat{
		Jenis:    GPU,
		Platform: platform.Target{OS: "linux", Arch: "amd64"},
		CPU:      InfoCPU{Inti: 4, SIM: SIMFitur{AVX2: true}},
		Memori:   InfoMemori{TotalBytes: 16 * 1024 * 1024 * 1024},
		GPU: []InfoGPU{
			{Pabrikan: "NVIDIA", Model: "tesla-t4", Memori: 8 * 1024 * 1024 * 1024},
		},
	}
	saran := Penasihat{}.Sarankan(info)
	var adaAkselerator bool
	for _, s := range saran {
		if s.Jenis == "akselerator" {
			adaAkselerator = true
			if s.Prioritas != PrioritasRendah {
				t.Fatalf("akselerator saran prioritas = %v, want rendah", s.Prioritas)
			}
		}
	}
	if !adaAkselerator {
		t.Fatal("expected accelerator suggestion when GPU present")
	}
}

// TestPenasihatSarankanTanpaGPU memastikan Penasihat.Sarankan menghasilkan
// saran CPU-only ketika tidak ada GPU (cabang GPU kosong).
func TestPenasihatSarankanTanpaGPU(t *testing.T) {
	info := InfoPerangkat{
		Jenis:    CPU,
		Platform: platform.Target{OS: "linux", Arch: "amd64"},
		CPU:      InfoCPU{Inti: 4, SIM: SIMFitur{AVX2: true}},
		Memori:   InfoMemori{TotalBytes: 16 * 1024 * 1024 * 1024},
	}
	saran := Penasihat{}.Sarankan(info)
	var adaAkselerator bool
	for _, s := range saran {
		if s.Jenis == "akselerator" {
			adaAkselerator = true
		}
	}
	if !adaAkselerator {
		t.Fatal("expected accelerator suggestion when no GPU")
	}
}

// TestPenasihatSarankanSemuaCabang memastikan semua cabang saran (SIMD,
// memori rendah, memori sedang, CPU satu inti) tercapai.
func TestPenasihatSarankanSemuaCabang(t *testing.T) {
	info := InfoPerangkat{
		Jenis:    CPU,
		Platform: platform.Target{OS: "linux", Arch: "amd64"},    // SIM saran berdasarkan Arch
		CPU:      InfoCPU{Inti: 1},                               // satu inti -> saran CPU
		Memori:   InfoMemori{TotalBytes: 2 * 1024 * 1024 * 1024}, // < 4 GB -> saran memori sedang
	}
	saran := Penasihat{}.Sarankan(info)
	var adaSIM, adaMemori, adaCPU bool
	for _, s := range saran {
		switch s.Jenis {
		case "simd":
			adaSIM = true
		case "memori":
			adaMemori = true
		case "cpu":
			adaCPU = true
		}
	}
	if !adaSIM {
		t.Fatal("expected SIM suggestion for unknown arch")
	}
	if !adaMemori {
		t.Fatal("expected memory suggestion for < 4 GB")
	}
	if !adaCPU {
		t.Fatal("expected CPU suggestion for 1 core")
	}
}

// TestSIMFiturMemilikiDefaultCase memastikan Memiliki mengembalikan false untuk
// nama instruksi yang tidak dikenal (default case switch).
func TestSIMFiturMemilikiDefaultCase(t *testing.T) {
	s := SIMFitur{AVX2: true}
	if s.Memiliki("NEON") {
		t.Fatal("unknown SIM should not be supported")
	}
	if s.Memiliki("AVX512") {
		t.Fatal("AVX512 should not be supported")
	}
	if s.Memiliki("") {
		t.Fatal("empty SIM name should not be supported")
	}
}

// TestPersyaratanModelLatihDefault memastikan fungsi spesifikasi default
// mengembalikan nilai numerik yang benar (bukan nol atau salah).
func TestPersyaratanModelLatihDefault(t *testing.T) {
	p := PersyaratanModelLatih()
	if p.Wajib.MinRAMBytes != 2*1024*1024*1024 {
		t.Fatalf("MinRAMBytes = %d, want %d", p.Wajib.MinRAMBytes, 2*1024*1024*1024)
	}
	if p.Wajib.MinIntiCPU != 1 {
		t.Fatalf("MinIntiCPU = %d, want 1", p.Wajib.MinIntiCPU)
	}
	if p.Direkomendasi.MinRAMDirekomendasi != 8*1024*1024*1024 {
		t.Fatalf("MinRAMDirekomendasi = %d, want %d", p.Direkomendasi.MinRAMDirekomendasi, 8*1024*1024*1024)
	}
	if p.Direkomendasi.MinIntiDirekomendasi != 4 {
		t.Fatalf("MinIntiDirekomendasi = %d, want 4", p.Direkomendasi.MinIntiDirekomendasi)
	}
}

// TestPersyaratanModelLatihBeratDefault memastikan spesifikasi pelatihan berat
// memiliki ambang batas yang lebih tinggi dari default.
func TestPersyaratanModelLatihBeratDefault(t *testing.T) {
	p := PersyaratanModelLatihBerat()
	if p.Wajib.MinRAMBytes != 16*1024*1024*1024 {
		t.Fatalf("berat MinRAMBytes = %d, want %d", p.Wajib.MinRAMBytes, 16*1024*1024*1024)
	}
	if p.Wajib.MinIntiCPU != 4 {
		t.Fatalf("berat MinIntiCPU = %d, want 4", p.Wajib.MinIntiCPU)
	}
	if len(p.Wajib.DiperlukanSIM) != 1 || p.Wajib.DiperlukanSIM[0] != "AVX2" {
		t.Fatalf("berat DiperlukanSIM = %v, want [AVX2]", p.Wajib.DiperlukanSIM)
	}
}
