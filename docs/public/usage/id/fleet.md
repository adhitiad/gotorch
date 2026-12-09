# Paket `fleet`

> Status: `Experimental` · Impor: `github.com/adhitiad/gotorch/src/fleet`

## Ringkasan

Paket fleet mendefinisikan kontrak control plane fleet worker: topologi cluster, worker group, dan instance; desired state yang dinyatakan operator; serta observed state yang dilaporkan worker. Desired dan observed state adalah tipe berbeda yang berversi skema. Fungsi `Plan` yang murni mengubah selisih keduanya menjadi aksi typed yang deterministik dan idempoten dengan owner, deadline, dan retry budget eksplisit. Paket ini tidak memiliki kode jaringan: ia tidak mendaftarkan worker, tidak menghubungi host remote, dan tidak mengeksekusi perintah.

## Penggunaan

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/fleet"
)

func main() {
	ctx := context.Background()
	store, err := fleet.NewStore(fleet.StoreOptions{})
	if err != nil {
		panic(err)
	}
	desired := fleet.DesiredState{
		SchemaVersion: fleet.SchemaVersion,
		ClusterID:     "cluster-a",
		Generation:    1,
		Groups: []fleet.DesiredGroup{{
			GroupID:  "inference",
			Replicas: 2,
			Revision: fleet.Revision{BinaryVersion: "v1.2.3", ConfigRevision: "cfg-7"},
		}},
	}
	if _, err := store.PutDesired(ctx, desired); err != nil {
		panic(err)
	}
	drifted := fleet.ObservedState{
		SchemaVersion: fleet.SchemaVersion,
		ClusterID:     "cluster-a",
		GroupID:       "inference",
		InstanceID:    "worker-1",
		Generation:    1,
		Sequence:      1,
		Revision:      fleet.Revision{BinaryVersion: "v1.2.3", ConfigRevision: "cfg-6"},
		Lifecycle:     fleet.LifecycleActive,
	}
	if _, err := store.ReportObserved(ctx, drifted); err != nil {
		panic(err)
	}
	actions, err := fleet.Plan(desired, store.ListObserved("cluster-a"), fleet.DefaultReconcilePolicy("controller-1"))
	if err != nil {
		panic(err)
	}
	for _, action := range actions {
		fmt.Println(action.Kind) // create_instance, lalu update_instance
	}
}
```

## Kontrak

- Desired state ditulis operator atau controller; observed state hanyalah laporan worker atas revisi biner, konfigurasi, dan model eksak yang benar-benar dijalankannya. Kesehatan tidak pernah disimpulkan hanya dari registrasi.
- `Generation` desired monoton dan berperan sebagai fencing token: generation lebih kecil adalah basi, generation sama dengan isi berbeda adalah konflik, dan pengulangan isi identik bersifat idempoten. Laporan observed membawa `Sequence` monoton per instance dengan aturan basi/konflik yang sama.
- Lifecycle adalah himpunan tertutup (`pending`, `active`, `draining`, `quarantined`, `failed`, `retired`) dengan tabel transisi eksplisit; `retired` terminal dan masuk kembali selalu melewati `pending`.
- `Plan` bersifat murni dan deterministik. Slot yang hilang menghasilkan `create_instance`, instance active/pending yang drift menghasilkan `update_instance`, instance draining/quarantined/failed yang drift menghasilkan `hold_instance` bukan update paksa, dan kelebihan instance atau group yang dihapus menghasilkan `retire_instance` (state lifecycle terburuk lebih dulu). Setiap aksi membawa idempotency key stabil, deadline policy, dan retry budget.
- Kebijakan retry terbatas dan tervalidasi: jumlah percobaan dibatasi, backoff berlipat sampai maksimum tanpa overflow, dan deadline aksi dibatasi. Idempotency key membuat pengulangan aksi aman; ia tidak mengklaim pengiriman jaringan exactly-once.
- Skema versi 1 membatasi group, replica, referensi model, input observed, dan aksi yang dihasilkan. Melebihi batas gagal tertutup dengan resource error, bukan rencana parsial.
- `Store` in-memory adalah referensi per-proses, bukan persistensi. Serving lokal tidak pernah mewajibkan controller fleet.
- Enrollment menukar secret bootstrap terscoped (`fleet:enroll`, terikat pada satu instance dan tenant) menjadi credential worker berumur pendek (`fleet:report`) hanya bila group ada pada desired state, trust domain terpetakan ke tenant tersebut, dan generation yang diharapkan cocok. Upaya duplikat, basi, konflik, sudah dicabut, sudah dirotasi, atau tak terautentikasi gagal tertutup dan diaudit tanpa secret. Request ID membuat percobaan ulang idempoten dan tidak pernah menerbitkan ulang secret.
- Worker mengautentikasi ulang lewat `AuthenticateWorker`. Rotasi mengembalikan secret baru dan menolak secret lama hasil rotasi; pencabutan mensyaratkan credential operator dengan `fleet:revoke`; credential worker kedaluwarsa melakukan enrollment ulang lewat secret bootstrap segar.
- Rekonsiliasi kapabilitas membandingkan advertisement worker terhadap manifest registry immutable untuk revisi model eksaknya: arsitektur, tokenizer, dtype, kuantisasi yang dideklarasikan, operator dan fitur wajib, batas konteks, dan versi runtime (titik numerik, mis. `1.2.0`). Revisi tak dikenal gagal tertutup.
- Kesiapan memisahkan empat dimensi: liveness proses, kesiapan worker, kesiapan model per revisi, dan draining. Worker eligible untuk placement hanya bila kapabilitasnya kompatibel dan setiap dimensi siap serta segar. Report dan snapshot basi dikeluarkan tanpa karantina.
- Advertisement tak kompatibel, korup, atau tak cocok identitasnya dikarantina di ledger. Karantina tidak pernah bersih otomatis oleh report kompatibel berikutnya; rekualifikasi adalah clear eksplisit oleh lapisan operator.
- Placement menambahkan query (revisi model, platform, konteks, memori, kuantisasi, operator dan dtype wajib) dan policy aplikasi opsional di atas verdict. Error policy menggagalkan query placement, bukan mengizinkan placement.
- Manifest deployment berversi dan tertanda tangan (Ed25519 atas digest kanonis, diverifikasi terhadap trust root registry; rotasi dan pencabutan mengikuti entri trust root). Manifest hanya mereferensikan revisi biner, konfigurasi, dan model; ia tidak pernah membawa konfigurasi inline atau secret.
- Penerapan deployment bersifat transaksional di control plane: struktur, signature, group pada desired state, dan preflight (versi API, platform, versi runtime, sumber daya memori/konteks, revisi model registry) wajib lolos sebelum desired state maju. Kegagalan apa pun membiarkan desired state dan riwayat deployment tidak berubah.
- Deployment tetap pending sampai setiap instance yang diinginkan melaporkan revisi eksak pada generation penerapan; update parsial tidak pernah menjadi ready. Deployment ready terakhir tetap tercatat sebagai known-good, dan rollback adalah penerapan ulang transaksional eksplisit atas revisi tersebut.
- Rolling update dibatasi hitungan surge dan unavailable yang eksplisit: satu langkah tidak pernah melebihi total replicas+surge dan tidak pernah men-drain di bawah floor ketersediaan. Dengan unavailable nol, drain menunggu hingga pengganti surge siap.
- Memulai drain menghentikan admission baru untuk instance itu sebelum sesi mana pun dikuras; placement menyingkirkan instance yang sedang draining.
- Deadline drain eksplisit: saat timeout, policy gagalkan sesi tersisa dengan hitungannya tercatat dan diaudit, atau batalkan drain dan kembalikan instance ke layanan. Sesi tidak pernah diakhiri senyap.
- Referensi model dan KV-cache hanya dilepas sesudah cleanup sesi terkonfirmasi (drained, atau diakhiri lalu dikonfirmasi bersih). Upaya pelepasan lebih awal gagal tertutup.
- Klasifikasi kegagalan membedakan crash, worker lambat, partition jaringan, state model tak sehat, dan bukti tak tentu. Kesunyian remote diklasifikasikan sebagai partition, bukan crash, kecuali supervisor melaporkan proses mati.
- Kegagalan berulang meningkat menjadi karantina sesudah ambang berurutan terkonfigurasi. Karantina bersih hanya lewat persetujuan operator eksplisit atau jalur policy (vonis sehat segar yang memenuhi streak terkonfigurasi); laporan sehat saja tidak pernah membersihkannya senyap-senyap.
- Pemulihan berbudget: permit membawa nomor attempt, backoff, dan idempotency key stabil dalam jendela geser, dan budget habis gagal tertutup. Instance terpartition tidak menerima permit pemulihan lintas partition.
- Permit operasi bersifat idempoten berdasarkan operation ID plus digest payload dalam ledger terbatas yang hanya mengeviksi operasi completed. Transport tetap at-least-once: ini mencegah efek samping ganda untuk ID berulang; ia tidak mengklaim pengiriman exactly-once.
- Checkpoint resume hanya dapat dipakai bila tersimpan dengan tanpa sesi aktif saat pengambilan. Checkpoint tak aman tidak dapat menerbitkan permit pemulihan.
- Control plane fleet adalah HTTP API terautentikasi terpisah (`/fleet/v1`) dari rute data-plane inference. Setiap operasi selain health mensyaratkan action credential operator terscoped (`fleet:inspect`, `fleet:configure`, `fleet:enroll`, `fleet:deploy`, `fleet:rollback`, `fleet:drain`, `fleet:retire`, `fleet:requalify`); secret hasil rotasi ditolak, badan dibatasi ukurannya, dan field JSON tak dikenal ditolak.
- Tidak ada operasi remote-shell: enroll, configure, deploy, drain, release, retire, rollback, dan requalify adalah panggilan typed ke layanan fleet yang sama, dan CLI `fleetctl` hanya berbicara ke API ini.

## Keterbatasan

- Experimental: enrollment dan deployment berjalan in-process dengan record in-memory. Eksekusi aksi rollout sisi worker (membuat proses, mengambil dan menerapkan revisi) dilakukan executor aplikasi; fleet mengoordinasikan batas, state drain, dan gerbang pelepasan, sedangkan lapisan runtime melakukan unload model dan reset KV cache begitu pelepasan tercatat. Manifest deployment tak bertanda tangan hanya diterima bila mode allow-unsigned lokal eksplisit diaktifkan. Transport terautentikasi (termasuk autentikasi sertifikat peer), penyimpanan enrollment durable, penerapan deployment, eksekusi rolling rollout, dan penyimpanan controller yang durable adalah lapisan terpisah di atas kontrak ini.
- Descriptor kapabilitas gateway belum membawa field dtype, versi runtime, atau fitur, sehingga adapter yang mengisi report fleet dari introspeksi runtime worker wajib dibangun sebelum placement fleet dapat mengatur worker gateway. Sumber manifest berbasis registry durable adalah wiring aplikasi; sumber peta in-memory adalah referensi lokal. Lifecycle state fleet tidak menggantikan kesiapan model gateway atau membership collective distributed.
- Kualitas klasifikasi bergantung pada bukti observer (umur heartbeat, keterjangkauan, sampel latensi, state proses). Koordinator bersifat in-memory dan tidak me-restart proses atau mem-fence worker terpartition di gateway dengan sendirinya sampai executor aplikasi me-wire-nya masuk. Penyajian handler kontrol (listener, terminasi TLS) adalah wiring aplikasi; respons enroll membawa secret worker sekali pakai dan hanya boleh melintasi saluran TLS terautentikasi.
- Operasi standalone lokal tidak membutuhkan control plane sama sekali: layanan yang sama dapat dipanggil in-process, dan serving inference berjalan tanpa controller fleet apa pun. Scheduler eksternal (misalnya container orchestrator) adalah adapter opsional yang mengimplementasikan interface layanan yang sama (desired store, manifest source, placement policy) di sekitar kontrak ini; semantik lifecycle inti tidak bergantung padanya.

## Lihat juga

- [Paket `gateway`](gateway.md) · [Paket `distributed`](distributed.md) · [Paket `registry`](registry.md) · [Paket `credential`](credential.md)
