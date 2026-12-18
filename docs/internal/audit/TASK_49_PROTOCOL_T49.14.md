# TASK_49 T49.14 — Protokol Kualifikasi Lintas Framework (Tahap 1)

> **Status:** Tahap 1 terkunci (2026-12-18) — dokumen protokol saja, tanpa host run. Seri bersih (Tahap 2) dan publikasi aditif (Tahap 3) menyusul.
> **Aturan keras:** reuse kolektor TASK_12 dan harness yang ada; tidak ada standar benchmark kedua; sel tidak sebanding tidak pernah diisi estimasi; angka historis tidak pernah diedit.

## 1. Matriks komparabilitas tunggal

Satu sumber: `TASK_49_AUDIT_T49.14.md` §3 (W1–W7 × GoTorch/PyTorch/Candle/Burn/TensorFlow) dengan status empat tingkat: **comparable / partially comparable / unsupported / not run**. Setiap baris baru wajib mengisi satu status + alasan; dilarang mengosongkan sel atau mengisi dengan angka proksi.

## 2. Aturan penyajian primer vs sekunder (Q6)

- Tabel verdict **selalu** GoTorch vs **PyTorch eager** pada strata yang sama. Tidak ada kolom "tercepat" lintas framework dan tidak ada peringkat agregat.
- Candle, Burn, TensorFlow disajikan di tabel **terpisah** sebagai lane sekunder (per workload/strata, dengan status komparabilitasnya).
- Tidak ada klaim superioritas kompetitor atau GoTorch dari subset kecil; verdict bersifat per workload/strata.

## 3. Definisi field (Q2/Q3)

| Field | Definisi | Catatan |
|---|---|---|
| median | median raw sample harness | tidak berubah |
| CV | stdev/mean, **kecuali** harness yang memakai stdev/median | denominator per harness dicatat di tabel: PyTorch `pstdev/mean`; TF/Candle/Burn `pstdev/median`; Go collector mengikuti TASK_12 |
| p50/p95 | dihitung dari raw sample yang sudah tersimpan | tidak ada harness baru; angka lama tidak diubah |
| throughput/latency | turunan berlabel (mis. token/s, ms/token) | selalu menyebut satuan dan strata |
| memori | metrik per framework: Go `heapAlloc`/peak-heap; PyTorch RSS puncak | **RSS vs heapAlloc tidak pernah dibandingkan langsung**; sel yang berbeda metrik ditandai partially comparable |
| warm-up | minimal satu iterasi untimed untuk seri baru | hanya seri baru; angka lama tetap apa adanya |

## 4. Strata

Pairing eksplisit: Go 1T vs eksternal 1T; Go 4T vs eksternal 4T. Sel dengan thread berbeda ditandai **partially comparable**, tidak dibandingkan diam-diam. Mode optimasi adalah strata terpisah: `eager` / `graph` / `compiled` tidak pernah dicampur dalam satu verdict; mode yang gagal dicatat `failed` + alasan (mis. PyTorch compile gagal karena MSVC absen).

## 5. Aturan verdict

Menggunakan ambang TASK_12/T48.5 **tanpa perubahan**:

- **Pass** = median terbaik Go yang didukung ≤ median PyTorch eager, strata sama, CV ≤20% di kedua sisi, **≥2 sesi bersih**.
- Selain itu **Partial/Blocked** dengan faktor terukur dicatat (bukan "mungkin lebih cepat").
- CV 20–35% = warning; CV >35% = inconclusive (tidak boleh dipakai untuk Pass).

## 6. Manifes lingkungan per seri (Q5)

Setiap seri baru menulis satu manifes: `git_head` + `git_dirty`, model CPU, power scheme, perintah persis, hash artefak, versi framework/backend, GOMAXPROCS/threads, tanggal. JSON lama tidak diedit.

## 7. Prosedur seri aditif (Q9)

- Namespace seri baru: `tools/gotorch-benchmark/inputs-t49.14-<YYYYMMDD>/` (raw + summary), dokumen audit baru di `docs/internal/audit/`.
- `docs/public/guides/PERFORMANCE_BASELINES.md` hanya menerima **bagian baru**; angka historis tidak disentuh.
- Hasil `not run` / `not comparable` tetap tercantum di seri.

## 8. Acceptance Tahap 1

- [x] Matriks komparabilitas tunggal (dirujuk dari audit §3).
- [x] Aturan penyajian primer/sekunder.
- [x] Definisi field termasuk CV per harness, p50/p95 dari raw, metrik memori yang tidak dicampur, warm-up.
- [x] Aturan verdict memakai ambang TASK_12 tanpa perubahan.
- [x] Manifes lingkungan dan prosedur seri aditif.
