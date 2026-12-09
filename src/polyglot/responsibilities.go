package polyglot

import (
	"fmt"
	"strings"

	"github.com/adhitiad/gotorch/src/errs"
)

// LanguageRole adalah pernyataan tanggung jawab satu bahasa pada satu
// area, beserta level integrasinya.
type LanguageRole struct {
	// Responsibility adalah pernyataan satu-dua kalimat tentang apa yang
	// dimiliki atau tidak dimiliki bahasa ini pada area ini.
	Responsibility string
	// Level adalah tingkat integrasi bahasa ini pada area ini.
	Level IntegrationLevel
}

// Validate memeriksa satu peran bahasa: pernyataan terisi, ter-trim,
// berbatas, dan level dikenal.
func (r LanguageRole) Validate() error {
	if strings.TrimSpace(r.Responsibility) == "" || r.Responsibility != strings.TrimSpace(r.Responsibility) {
		return fmt.Errorf("%w: responsibility statement is required and must be trimmed", errs.ErrInvalidArgument)
	}
	if len(r.Responsibility) > MaxResponsibilityBytes {
		return fmt.Errorf("%w: responsibility statement exceeds %d bytes", errs.ErrResourceExhausted, MaxResponsibilityBytes)
	}
	if err := r.Level.Validate(); err != nil {
		return err
	}
	return nil
}

// ResponsibilityEntry adalah satu baris matriks tanggung jawab: satu
// area kemampuan beserta peran Go, Python, dan Rust di atasnya.
type ResponsibilityEntry struct {
	// Area adalah nama kanonik area kemampuan (token berbatas).
	Area string
	// GoCore adalah peran core GoTorch.
	GoCore LanguageRole
	// PythonTooling adalah peran tooling Python eksternal.
	PythonTooling LanguageRole
	// RustAdapter adalah peran adapter compute Rust opsional.
	RustAdapter LanguageRole
}

// Validate memeriksa satu baris matriks beserta invarian lintas-bahasa
// yang menjadi jaminan kontrak:
//
//   - core Go tidak pernah berstatus Unsupported pada area yang
//     didefinisikan matriks;
//   - Python tidak pernah Required (core tidak bergantung pada Python);
//   - Rust tidak pernah Required (fallback Pure Go selalu tersedia).
func (e ResponsibilityEntry) Validate() error {
	if !validToken(e.Area, MaxAreaBytes) {
		return fmt.Errorf("%w: invalid responsibility area %q", errs.ErrInvalidArgument, e.Area)
	}
	if err := e.GoCore.Validate(); err != nil {
		return fmt.Errorf("%s go role: %w", e.Area, err)
	}
	if err := e.PythonTooling.Validate(); err != nil {
		return fmt.Errorf("%s python role: %w", e.Area, err)
	}
	if err := e.RustAdapter.Validate(); err != nil {
		return fmt.Errorf("%s rust role: %w", e.Area, err)
	}
	if e.GoCore.Level == IntegrationUnsupported {
		return fmt.Errorf("%w: %s go role must not be unsupported", errs.ErrInvalidState, e.Area)
	}
	if e.PythonTooling.Level == IntegrationRequired {
		return fmt.Errorf("%w: %s python role must not be required: core must not depend on Python", errs.ErrInvalidState, e.Area)
	}
	if e.RustAdapter.Level == IntegrationRequired {
		return fmt.Errorf("%w: %s rust role must not be required: Pure Go fallback must remain available", errs.ErrInvalidState, e.Area)
	}
	return nil
}

// responsibilityMatrix adalah matriks tertutup yang diterbitkan paket
// ini pada ContractVersion 1. Baris baru atau perubahan level adalah
// perubahan kompatibilitas dan harus menaikkan ContractVersion.
var responsibilityMatrix = []ResponsibilityEntry{
	{
		Area:          "tensor_semantics",
		GoCore:        LanguageRole{Responsibility: "Memiliki semantik tensor, dtype, shape, layout, aliasing, dan kepemilikan storage.", Level: IntegrationRequired},
		PythonTooling: LanguageRole{Responsibility: "Tidak membawa semantik objek Python melintasi batas; hanya artefak tervalidasi yang diterima.", Level: IntegrationUnsupported},
		RustAdapter:   LanguageRole{Responsibility: "Tidak memiliki semantik tensor; hanya payload tervalidasi yang dinyatakan host yang boleh diproses.", Level: IntegrationUnsupported},
	},
	{
		Area:          "model_loading_and_inference",
		GoCore:        LanguageRole{Responsibility: "Memiliki loading model, lifecycle inferensi, dan eksekusi lokal yang didukung.", Level: IntegrationRequired},
		PythonTooling: LanguageRole{Responsibility: "Tidak menjalankan subprocess atau interpreter Python pada jalur inferensi yang didukung.", Level: IntegrationUnsupported},
		RustAdapter:   LanguageRole{Responsibility: "Tidak memiliki lifecycle inferensi; worker compute bukan runtime model.", Level: IntegrationUnsupported},
	},
	{
		Area:          "memory_scheduling_and_orchestration",
		GoCore:        LanguageRole{Responsibility: "Memiliki memori, penjadwalan, dan orkestrasi runtime.", Level: IntegrationRequired},
		PythonTooling: LanguageRole{Responsibility: "Tidak mengatur memori atau penjadwalan runtime GoTorch.", Level: IntegrationUnsupported},
		RustAdapter:   LanguageRole{Responsibility: "Tidak mengatur alokasi host; tunduk pada batas yang dinyatakan host.", Level: IntegrationUnsupported},
	},
	{
		Area:          "distributed_control",
		GoCore:        LanguageRole{Responsibility: "Memiliki identitas run/worker, kontrol terdistribusi, dan batas kepercayaan.", Level: IntegrationRequired},
		PythonTooling: LanguageRole{Responsibility: "Tidak menjadi peer kontrol terdistribusi.", Level: IntegrationUnsupported},
		RustAdapter:   LanguageRole{Responsibility: "Tidak memiliki kontrol; identitas worker diverifikasi oleh host Go.", Level: IntegrationUnsupported},
	},
	{
		Area:          "dataset_preparation",
		GoCore:        LanguageRole{Responsibility: "Menyediakan jalur data Go untuk dataset yang didukung.", Level: IntegrationRequired},
		PythonTooling: LanguageRole{Responsibility: "Menyiapkan dataset secara eksternal yang menghasilkan artefak terdeklarasi.", Level: IntegrationOptional},
		RustAdapter:   LanguageRole{Responsibility: "Tidak menyiapkan dataset.", Level: IntegrationUnsupported},
	},
	{
		Area:          "training_and_finetuning",
		GoCore:        LanguageRole{Responsibility: "Menyediakan recipe training dan fine-tuning Go yang terdeklarasi.", Level: IntegrationRequired},
		PythonTooling: LanguageRole{Responsibility: "Melatih di luar core dan mengekspor artefak; core hanya memvalidasi hasil ekspor.", Level: IntegrationOptional},
		RustAdapter:   LanguageRole{Responsibility: "Tidak melatih model.", Level: IntegrationUnsupported},
	},
	{
		Area:          "artifact_conversion_and_export",
		GoCore:        LanguageRole{Responsibility: "Memvalidasi, mengimpor, dan mengekspor profil artefak yang terdeklarasi.", Level: IntegrationRequired},
		PythonTooling: LanguageRole{Responsibility: "Menghasilkan artefak terdeklarasi sebagai producer eksternal; checkpoint pickle ditolak core.", Level: IntegrationOptional},
		RustAdapter:   LanguageRole{Responsibility: "Tidak menghasilkan artefak model pada kontrak ini.", Level: IntegrationUnsupported},
	},
	{
		Area:          "compute_kernels",
		GoCore:        LanguageRole{Responsibility: "Kernel Pure Go adalah referensi kebenaran dan fallback wajib untuk setiap operasi yang didukung.", Level: IntegrationRequired},
		PythonTooling: LanguageRole{Responsibility: "Tidak menyediakan kernel untuk runtime yang didukung.", Level: IntegrationUnsupported},
		RustAdapter:   LanguageRole{Responsibility: "Adapter proses terisolasi opsional hanya untuk subset operasi terukur; hasil wajib paritas Pure Go dan fallback selalu tersedia.", Level: IntegrationExperimental},
	},
	{
		Area:          "adapter_protocol_and_transport",
		GoCore:        LanguageRole{Responsibility: "Sisi host protokol adapter: negosiasi, autentikasi, batas, deadline, dan semantik kegagalan.", Level: IntegrationRequired},
		PythonTooling: LanguageRole{Responsibility: "Python bukan worker compute adapter pada kontrak ini.", Level: IntegrationUnsupported},
		RustAdapter:   LanguageRole{Responsibility: "Sisi worker protokol untuk adapter compute yang lolos negosiasi dan kualifikasi.", Level: IntegrationExperimental},
	},
	{
		Area:          "agent_and_rag_orchestration",
		GoCore:        LanguageRole{Responsibility: "Memiliki orkestrasi workflow, tool, dan retrieval.", Level: IntegrationRequired},
		PythonTooling: LanguageRole{Responsibility: "Tidak menjalankan orkestrasi agent/RAG di dalam runtime yang didukung.", Level: IntegrationUnsupported},
		RustAdapter:   LanguageRole{Responsibility: "Tidak menjalankan orkestrasi agent/RAG.", Level: IntegrationUnsupported},
	},
}

// Responsibilities mengembalikan salinan matriks tanggung jawab aktif.
func Responsibilities() []ResponsibilityEntry {
	result := make([]ResponsibilityEntry, len(responsibilityMatrix))
	copy(result, responsibilityMatrix)
	return result
}

// LookupResponsibility mencari satu baris matriks berdasarkan area.
func LookupResponsibility(area string) (ResponsibilityEntry, bool) {
	for _, entry := range responsibilityMatrix {
		if entry.Area == area {
			return entry, true
		}
	}
	return ResponsibilityEntry{}, false
}

// ValidateResponsibilities memeriksa satu matriks tanggung jawab:
// tidak kosong, berbatas jumlah area, setiap baris valid, dan area
// unik. Invarian per-baris ditegakkan oleh ResponsibilityEntry.Validate.
func ValidateResponsibilities(entries []ResponsibilityEntry) error {
	if len(entries) == 0 {
		return fmt.Errorf("%w: responsibility matrix is empty", errs.ErrInvalidState)
	}
	if len(entries) > MaxResponsibilityAreas {
		return fmt.Errorf("%w: responsibility matrix exceeds %d areas", errs.ErrResourceExhausted, MaxResponsibilityAreas)
	}
	seen := make(map[string]struct{}, len(entries))
	for i, entry := range entries {
		if err := entry.Validate(); err != nil {
			return fmt.Errorf("entry %d: %w", i, err)
		}
		if _, exists := seen[entry.Area]; exists {
			return fmt.Errorf("%w: duplicate responsibility area %q", errs.ErrInvalidArgument, entry.Area)
		}
		seen[entry.Area] = struct{}{}
	}
	return nil
}
