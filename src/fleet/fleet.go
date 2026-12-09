// Package fleet mendefinisikan kontrak control-plane siklus hidup
// worker fleet: topologi cluster/group/instance, desired state yang
// diinginkan operator, dan observed state yang dilaporkan worker.
//
// Paket ini sengaja menjadi lapisan kontrak tanpa jaringan: ia tidak
// menghubungi proses remote dan tidak mengeksekusi perintah apa pun.
// EnrollmentService pada enrollment.go menukar secret bootstrap
// sekali pakai menjadi credential worker lewat credential.Manager
// (TASK_22) di dalam proses yang sama; pengiriman request lewat
// transport terautentikasi adalah pekerjaan aplikasi di atas paket
// ini. Identitas collective per-run tetap milik paket distributed,
// direktori serving data-plane tetap milik paket gateway, dan manifest
// artefak tetap milik paket registry. Fleet duduk di atas ketiganya:
// desired state menyatakan revisi biner/konfigurasi/model yang harus
// berjalan, observed state menyatakan revisi eksak yang benar-benar
// dilaporkan worker, dan Plan pada reconcile.go mengubah selisih
// keduanya menjadi urutan aksi typed yang deterministik dan idempoten.
// CapabilityReconciler pada capability.go merekonsiliasi advertisement
// kapabilitas worker terhadap manifest registry immutable dan
// readiness snapshot empat dimensi, dan hanya worker yang lolos yang
// boleh dipilih placement.
//
// Semua state berversi skema (SchemaVersion) dan dibatasi ukurannya.
// Desired state dan observed state adalah tipe yang berbeda dan tidak
// pernah dapat tertukar: desired ditulis operator/controller, observed
// hanya boleh berasal dari laporan worker yang terikat pada
// credential worker hasil enrollment (lihat WorkerBinding).
package fleet

import (
	"errors"
	"fmt"
	"time"

	"github.com/adhitiad/gotorch/src/errs"
)

// SchemaVersion adalah versi skema fleet state yang didukung paket ini.
// Perubahan bentuk field wajib menaikkan versi ini dan menolak versi lain.
const SchemaVersion = 1

// Batas keamanan skema v1. Batas ini adalah pagar anti-alokasi-tak-terbatas
// untuk input tak tepercaya, bukan batas produk: menaikkannya adalah
// keputusan versi skema, bukan penyesuaian diam-diam pemanggil.
const (
	maxIDLen             = 128
	maxRevisionTokenLen  = 128
	maxGroups            = 32
	maxReplicasPerGroup  = 256
	maxModelRefs         = 32
	maxPlanActions       = 4096
	maxObservedInPlan    = 4096
	defaultMaxInstances  = 1024
	maxStoreInstances    = 1 << 20
	maxReconcileAttempts = 32
)

// Sentinel error paket fleet. Pemanggil membedakan state basi,
// konflik generation, dan cluster mismatch dengan errors.Is tanpa
// bergantung pada teks pesan.
var (
	ErrStaleState         = errors.New("gotorch: fleet state is stale")
	ErrGenerationConflict = errors.New("gotorch: fleet generation conflict")
	ErrClusterMismatch    = errors.New("gotorch: fleet cluster mismatch")
)

// LifecycleState adalah state siklus hidup satu instance worker menurut
// control plane. State ini BUKAN kesiapan model (milik gateway
// ModelState) dan BUKAN membership collective (milik distributed
// WorkerStatus): ia menyatakan posisi instance dalam fleet, bukan
// apakah ia boleh menerima routing.
type LifecycleState string

const (
	// LifecyclePending berarti instance diinginkan tetapi belum ada
	// observed state aktif darinya; registrasi ulang/rekualifikasi
	// selalu masuk lewat state ini.
	LifecyclePending LifecycleState = "pending"
	// LifecycleActive berarti instance teramati menjalankan revisinya.
	// Active tidak pernah disimpulkan hanya dari registrasi: ia harus
	// berasal dari laporan observed yang segar.
	LifecycleActive LifecycleState = "active"
	// LifecycleDraining berarti instance berhenti menerima pekerjaan
	// baru dan menyelesaikan pekerjaan yang sudah diterima.
	LifecycleDraining LifecycleState = "draining"
	// LifecycleQuarantined berarti instance disingkirkan dari pekerjaan
	// baru karena state korup atau advertisement tak kompatibel, dan
	// hanya boleh kembali lewat rekualifikasi (pending).
	LifecycleQuarantined LifecycleState = "quarantined"
	// LifecycleFailed berarti instance gagal (crash/timeout/laporan
	// tak sehat) dan hanya boleh kembali lewat pending.
	LifecycleFailed LifecycleState = "failed"
	// LifecycleRetired adalah state terminal: instance tidak lagi
	// dihitung sebagai slot dan tidak pernah bertransisi keluar.
	LifecycleRetired LifecycleState = "retired"
)

// Validate memeriksa lifecycle state adalah salah satu nilai tertutup.
func (s LifecycleState) Validate() error {
	switch s {
	case LifecyclePending, LifecycleActive, LifecycleDraining,
		LifecycleQuarantined, LifecycleFailed, LifecycleRetired:
		return nil
	default:
		return fmt.Errorf("%w: unknown lifecycle state %q", errs.ErrInvalidArgument, s)
	}
}

// CanTransition melaporkan apakah transisi lifecycle from->to diizinkan.
// Laporan dengan state yang sama selalu diizinkan (idempoten terhadap
// replay laporan yang sama). Tabel transisi sengaja sempit:
//
//	pending      -> active, failed, retired
//	active       -> draining, quarantined, failed, retired
//	draining     -> active (drain dibatalkan), failed, retired
//	quarantined  -> pending (wajib rekualifikasi), retired
//	failed       -> pending (recovery terbatas), retired
//	retired      -> tidak ada
func CanTransition(from, to LifecycleState) bool {
	if err := from.Validate(); err != nil {
		return false
	}
	if err := to.Validate(); err != nil {
		return false
	}
	if from == to {
		return true
	}
	switch from {
	case LifecyclePending:
		return to == LifecycleActive || to == LifecycleFailed || to == LifecycleRetired
	case LifecycleActive:
		return to == LifecycleDraining || to == LifecycleQuarantined ||
			to == LifecycleFailed || to == LifecycleRetired
	case LifecycleDraining:
		return to == LifecycleActive || to == LifecycleFailed || to == LifecycleRetired
	case LifecycleQuarantined:
		return to == LifecyclePending || to == LifecycleRetired
	case LifecycleFailed:
		return to == LifecyclePending || to == LifecycleRetired
	default: // retired
		return false
	}
}

// ModelRef menunjuk satu revisi model immutable. Revision adalah string
// revisi registry (mis. digest atau versi terbit), bukan alias yang
// dapat berubah: resolusi alias adalah pekerjaan registry.
type ModelRef struct {
	ModelID  string `json:"model_id"`
	Revision string `json:"revision"`
}

// Revision adalah revisi deployment eksak yang harus (desired) atau sedang
// (observed) dijalankan satu kelompok worker. Ketiga komponen dilaporkan
// apa adanya oleh worker; controller tidak pernah menganggapnya berjalan
// hanya karena diinginkan.
type Revision struct {
	BinaryVersion  string     `json:"binary_version"`
	ConfigRevision string     `json:"config_revision"`
	Models         []ModelRef `json:"models,omitempty"`
}

// DesiredGroup adalah keinginan operator untuk satu worker group:
// jumlah instance dan revisi yang harus mereka jalankan.
type DesiredGroup struct {
	GroupID  string   `json:"group_id"`
	Replicas uint32   `json:"replicas"`
	Revision Revision `json:"revision"`
}

// DesiredState adalah keadaan yang diinginkan untuk satu cluster pada
// satu generation. Generation monoton naik dan berfungsi sebagai
// fencing token: generation yang lebih kecil dari tersimpan adalah basi
// dan ditolak, generation yang sama dengan isi berbeda adalah konflik.
type DesiredState struct {
	SchemaVersion int            `json:"schema_version"`
	ClusterID     string         `json:"cluster_id"`
	Generation    uint64         `json:"generation"`
	Groups        []DesiredGroup `json:"groups"`
}

// ObservedState adalah laporan satu instance worker: revisi eksak yang
// benar-benar dijalankan dan posisinya dalam siklus hidup fleet.
//
// Generation adalah desired generation terakhir yang diakui instance
// (0 berarti belum mengakui generation apa pun). Sequence adalah nomor
// urut monoton yang diterbitkan pelapor dan dipakai lapisan atas untuk
// menolak laporan basi/salinan-ulang (replay); paket ini hanya
// membandingkannya, tidak menerbitkannya. ReportedAt adalah waktu dari
// jam pelapor; ia adalah klaim, bukan bukti, dan tidak dipakai sebagai
// fencing oleh paket ini.
type ObservedState struct {
	SchemaVersion int            `json:"schema_version"`
	ClusterID     string         `json:"cluster_id"`
	GroupID       string         `json:"group_id"`
	InstanceID    string         `json:"instance_id"`
	Generation    uint64         `json:"generation"`
	Sequence      uint64         `json:"sequence"`
	Revision      Revision       `json:"revision"`
	Lifecycle     LifecycleState `json:"lifecycle"`
	ReportedAt    time.Time      `json:"reported_at,omitempty"`
}
