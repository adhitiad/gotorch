package device

import (
	"testing"

	"github.com/adhitiad/gotorch/src/platform"
)

func TestJenisPerangkatString(t *testing.T) {
	cases := []struct {
		j    JenisPerangkat
		want string
	}{
		{CPU, "cpu"},
		{GPU, "gpu"},
		{APU, "apu"},
		{TPU, "tpu"},
		{NPU, "npu"},
		{TidakDiketahui, "tidak_diketahui"},
		{JenisPerangkat(99), "tidak_diketahui"},
	}
	for _, tc := range cases {
		if got := tc.j.String(); got != tc.want {
			t.Fatalf("JenisPerangkat(%d).String = %q, want %q", tc.j, got, tc.want)
		}
	}
}

func TestSIMFiturMemiliki(t *testing.T) {
	s := SIMFitur{AVX2: true, AES: true}
	if !s.Memiliki("AVX2") {
		t.Fatal("AVX2 should be supported")
	}
	if !s.Memiliki("AES") {
		t.Fatal("AES should be supported")
	}
	if s.Memiliki("ASIMD") {
		t.Fatal("ASIMD should not be supported")
	}
	if s.Memiliki("NEON") {
		t.Fatal("unknown SIM should not be supported")
	}
}

func TestPemeriksaLulus(t *testing.T) {
	info := InfoPerangkat{
		Jenis:    CPU,
		Platform: platform.Target{OS: "linux", Arch: "amd64"},
		CPU: InfoCPU{
			Inti: 4,
			SIM:  SIMFitur{AVX2: true, AES: true},
		},
		Memori: InfoMemori{TotalBytes: 8 * 1024 * 1024 * 1024},
	}

	persyaratan := PersyaratanDefault()
	pemeriksa := Pemeriksa{}

	if !pemeriksa.Lulus(info, persyaratan) {
		t.Fatal("device should pass default requirements")
	}
}

func TestPemeriksaGagalKurangRAM(t *testing.T) {
	info := InfoPerangkat{
		Jenis:    CPU,
		Platform: platform.Target{OS: "linux", Arch: "amd64"},
		CPU:      InfoCPU{Inti: 4},
		Memori:   InfoMemori{TotalBytes: 1 * 1024 * 1024 * 1024}, // 1 GB < 2 GB minimum
	}

	persyaratan := PersyaratanDefault()
	pemeriksa := Pemeriksa{}

	if pemeriksa.Lulus(info, persyaratan) {
		t.Fatal("device with 1 GB RAM should fail default requirements")
	}

	pelanggaran := pemeriksa.Memeriksa(info, persyaratan)
	if len(pelanggaran) == 0 {
		t.Fatal("expected at least one violation")
	}
	if pelanggaran[0].Tingkat != TingkatKesalahan {
		t.Fatalf("expected error level, got %v", pelanggaran[0].Tingkat)
	}
}

func TestPemeriksaPeringatanSIM(t *testing.T) {
	info := InfoPerangkat{
		Jenis:    CPU,
		Platform: platform.Target{OS: "linux", Arch: "amd64"},
		CPU:      InfoCPU{Inti: 4, SIM: SIMFitur{}}, // no AVX2
		Memori:   InfoMemori{TotalBytes: 8 * 1024 * 1024 * 1024},
	}

	persyaratan := PersyaratanDefault()
	pemeriksa := Pemeriksa{}

	if !pemeriksa.Lulus(info, persyaratan) {
		t.Fatal("device should still pass (missing SIM is warning only)")
	}

	pelanggaran := pemeriksa.Memeriksa(info, persyaratan)
	if len(pelanggaran) == 0 {
		t.Fatal("expected at least one warning for missing SIM")
	}
	if pelanggaran[0].Tingkat != TingkatPeringatan {
		t.Fatalf("expected warning level, got %v", pelanggaran[0].Tingkat)
	}
}

func TestPenasihatSarankan(t *testing.T) {
	info := InfoPerangkat{
		Jenis:    CPU,
		Platform: platform.Target{OS: "linux", Arch: "amd64"},
		CPU:      InfoCPU{Inti: 1, SIM: SIMFitur{}},
		Memori:   InfoMemori{TotalBytes: 2 * 1024 * 1024 * 1024},
	}

	penasihat := Penasihat{}
	saran := penasihat.Sarankan(info)

	if len(saran) == 0 {
		t.Fatal("expected at least one suggestion")
	}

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
		t.Fatal("expected SIM suggestion")
	}
	if !adaMemori {
		t.Fatal("expected memory suggestion")
	}
	if !adaCPU {
		t.Fatal("expected CPU suggestion")
	}
}

func TestInfoPerangkatString(t *testing.T) {
	info := InfoPerangkat{
		Jenis:    CPU,
		Platform: platform.Target{OS: "windows", Arch: "amd64"},
		CPU:      InfoCPU{ModelNama: "Intel Core i7"},
		Memori:   InfoMemori{TotalBytes: 16 * 1024 * 1024 * 1024},
	}
	s := info.String()
	if s == "" {
		t.Fatal("String() should not be empty")
	}
}
