# Kebijakan Dokumentasi Internal — Kenapa Semua Di-commit ke Repo

> Tanggal: 2026-12-10. Keputusan pemilik repo pada percakapan ini:
> hasil pekerjaan (termasuk seluruh `docs/internal/`) di-commit dan
> di-push, dan aturan pengabaian diubah agar itu terjadi secara normal
> tanpa `git add -f`.

## Alasan

1. **Bukti adalah bagian dari deliverable.** Klaim status di
   `docs/internal/planning/TASK.md` dan `TASK_**.md` hanya sah bila
   rantai buktinya (audit, laporan kualifikasi, catatan pengukuran)
   ikut terverersi di repo yang sama. Dokumen yang hanya ada di satu
   mesin membuat klaim tidak dapat diaudit ulang dari checkout bersih.
2. **Satu sumber kebenaran.** Planning, proses, dan audit bukan catatan
   pribadi yang kebetulan disimpan di repo; isinya menentukan apa yang
   dikerjakan agen berikutnya. Menyembunyikannya di `.gitignore`
   menciptakan dua realitas: repo publik dan keadaan mesin lokal.
3. **Reproduksi.** Artefak bukti (prompt evaluasi, hash checkpoint,
   perintah benchmark, hasil fuzz) harus dapat ditemukan ulang oleh
   kontributor lain dari riwayat git yang sama dengan kodenya.

## Yang berubah

- Baris `/docs/internal/` dihapus dari `.gitignore`. Berkas planning,
  process, dan audit baru kini terlacak normal saat `git add`;
  berkas lama yang sebelumnya hanya ada lokal ikut di-commit pada
  perubahan yang sama (pindai pola kredensial bersih sebelum commit).
- `AGENTS.md` diperbarui: `docs/internal/` adalah records yang
  sengaja diversi; isinya tetap tidak disalin ke `docs/public/`
  (publikasi pengguna tetap lewat dokumen publik yang kurasi).

## Yang tetap lokal (tidak di-commit)

- Artefak hasil generate: `/benchmarks/`, `/release-artifacts/`,
  `/RELEASE_NOTES.md`.
- Index tooling lokal: `/.codegraph/`.
- Biner model/checkpoint (mis. GGUF kualifikasi): tidak pernah masuk
  repo; kualifikasi memakai jalur env-gated + SHA-256 terpin.
- Rahasia dalam bentuk apa pun: dilarang keras di commit (kredensial,
  token, kunci privat, data pengguna). Bila ragu, jangan commit berkas
  itu dan tanyakan ke pemilik.

## Konsekuensi praktis

- Menulis catatan planning/audit baru = berkas biasa; tidak perlu
  force-add. Reviewer membaca bukti bersama diff kode dalam satu PR.
- Commit yang menyentuh status tugas wajib menyertakan perubahan
  checklist dan bukti pada sesi yang sama (aturan lama yang tidak
  berubah), kini termasuk berkas audit baru bila ada.
