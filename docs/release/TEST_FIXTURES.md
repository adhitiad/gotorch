# Dokumentasi Test Fixture — T25.4.5

> **Status:** Inventarisasi per 12 Desember 2026 (T25.4.5; baris `src/interop/testdata/pytorch-checkpoint/` ditambahkan oleh TASK_40 T40.2 dan baris `tensorflow-checkpoint/`, `jax-checkpoint/`, `mlx-checkpoint/` oleh TASK_40 T40.3 pada 12 Desember 2026). Berlaku untuk seluruh fixture yang dipakai test dan pipeline rilis.

## 1. Inventarisasi

Fixture test berada di direktori `testdata/` per paket. Benchmark input dipisahkan di tempat lain (§4) dan tidak pernah dibaca sebagai fixture test.

| Direktori | File | Fungsi |
|---|---|---|
| `src/data/testdata/` | `manifest.jsonl`, `tiny.png`, `tone.wav`, `frame-000.png`, `frame-001.png`, `frame-002.png` | Sampel kecil deterministik untuk loader/manifes data dan media |
| `src/distributed/testdata/` | 3 file biner kecil (nama adalah hash konten) | Fixture serialisasi/pesan distributed |
| `src/interop/testdata/pytorch-checkpoint/` | `state_dict.pt`, `state_dict.safetensors`, `state_dict.conversion.json`, `lightning.ckpt`, `lightning.safetensors`, `lightning.conversion.json` | Golden fixture konversi checkpoint PyTorch (TASK_40 T40.2); sumber `.pt`/`.ckpt` hanya dibaca converter Python terpin, test Go memverifikasi record konversi + SafeTensors tanpa Python |
| `src/interop/testdata/tensorflow-checkpoint/` | `checkpoint`, `model-1.index`, `model-1.data-00000-of-00001`, `model.safetensors`, `model.conversion.json` | Golden fixture konversi checkpoint TensorFlow V2 (TASK_40 T40.3); test Go memverifikasi record framework + SafeTensors tanpa TensorFlow |
| `src/interop/testdata/jax-checkpoint/` | `checkpoint/` (10 berkas Orbax), `model.safetensors`, `model.conversion.json` | Golden fixture konversi checkpoint Orbax/JAX/Flax (TASK_40 T40.3); direktori sumber dipin per instans karena bytes Orbax tidak deterministik antar-save |
| `src/interop/testdata/mlx-checkpoint/` | `weights.safetensors`, `config.json`, `model.safetensors`, `model.conversion.json` | Golden fixture paket MLX (TASK_40 T40.3); paket ditulis library safetensors terpin dengan nama MLX (runtime MLX tidak dapat dimuat di host Windows referensi — lihat audit T40.3 §3) |
| `src/quantization/testdata/` | `double_quant_params_v1.bin` + 1 file hash | Parameter kuantisasi ganda |
| `src/ragged/testdata/` | 1 file hash | Struktur ragged |
| `src/registry/testdata/polyglot-python/` | `manifest.json`, `tokenizer.json` (226 byte, LF kanonik), `weights.safetensors` | Fixture interoperabilitas Python→Go; manifest mencatat digest lengkap (§2) |
| `src/sparse/testdata/` | 2 file hash | Matriks sparse |
| `src/tensor/testdata/` | 1 file hash | Serialisasi tensor |
| `src/training/testdata/` | `checkpoint_regression_v1.bin` + 1 file hash | Regresi format checkpoint v1 |

Total terinventarisasi per 12 Desember 2026: 47 file pada 12 direktori. Tidak ada test yang bergantung pada path lokal developer, direktori home, atau data eksternal jaringan: pencarian teks untuk rujukan path absolut (`C:\Users`, `/home/runner`, `USERPROFILE`) pada seluruh `*_test.go` kosong, dan seluruh fixture dibaca relatif terhadap direktori paket (`testdata/...`).

## 2. Integritas fixture

- **Polyglot Python fixture** adalah yang paling ketat: `manifest.json` mencatat digest SHA-256 dan ukuran setiap artefak, digest kosakata tokenizer, dan `min_runtime_version` yang harus sama dengan inti `gotorch.Version` berjalan — pada pohon development bentuknya `<core>-dev`, sehingga perbandingan memakai inti versinya (diuji di `src/registry/polyglot_fixture_test.go`). Timestamp di dalam manifest adalah tanggal tetap, bukan waktu dinding, sehingga regenerasi bersifat deterministik.
- **Fixture checkpoint PyTorch** (`src/interop/testdata/pytorch-checkpoint/`, TASK_40 T40.2) juga berdigest lengkap: setiap `*.conversion.json` adalah `interop.PyTorchConversionRecord` ketat yang mencatat digest dan ukuran sumber serta keluaran, identitas converter terpin, dan daftar kunci yang dilewati. `TestT402GoldenPyTorchCheckpointsMatchPinnedValues` menghitung ulang digest sumber dan keluaran dari byte fixture, memparse SafeTensors dengan parser GoTorch, dan membandingkan kunci/bentuk/dtype/nilai payload dengan ekspektasi terpin di test — semua tanpa Python. Sumber `.pt`/`.ckpt` tidak pernah dibuka oleh test Go sebagai payload selain hashing byte.
- **Fixture checkpoint framework** (`src/interop/testdata/tensorflow-checkpoint/`, `jax-checkpoint/`, `mlx-checkpoint/` — TASK_40 T40.3) memakai `interop.FrameworkConversionRecord` ketat: setiap record mencatat digest+ukuran **seluruh berkas sumber** (bukan satu berkas), identitas converter terpin per framework, pemetaan nama sumber→kanonik, dan kunci yang dilewati. `TestT403GoldenFrameworkCheckpointsMatchPinnedValues` menghitung ulang digest semua berkas sumber dan membandingkan kunci/bentuk/dtype/nilai payload — semuanya tanpa runtime TensorFlow/JAX/MLX. Fixture MLX adalah paket safetensors berkontanta sintetis (runtime MLX tidak dapat dimuat di host Windows referensi; keterbatasan ini tercatat di audit T40.3 §3 dan langsung tercermin pada `framework_runtime=false` di recordnya).
- **Byte-identical lintas platform** dijamin oleh `.gitattributes`: file JSON fixture polyglot dipaksa `eol=lf`, `weights.safetensors` ditandai `binary`, dan file Go/YAML/Markdown di seluruh repo dipaksa LF. Baris yang sama kini juga berlaku untuk `src/interop/testdata/pytorch-checkpoint/` (`*.json` LF; `*.safetensors`, `*.pt`, `*.ckpt` binary) dan untuk `tools/pytorch-checkpoint-converter/*.py` + `requirements.lock` (LF), karena digest converter dan digest lock dependensi tercatat byte demi byte di dalam record konversi. Aturan LF/binary yang sama kini juga mencakup fixture T40.3 (`tensorflow-checkpoint/`, `jax-checkpoint/`, `mlx-checkpoint/` — record JSON LF, sisanya binary; direktori Orbax utuh binary kecuali `model.conversion.json`) dan ketiga direktori converter framework. Regresi CRLF pada fixture tokenizer ditutup oleh test khusus (T25.1): ukuran kanonik 226 byte dan digest cocok dengan manifest pada Windows maupun Linux.
- **Fixture golden biner lain** dijaga oleh asersi nilai eksak di test masing-masing (round-trip serialisasi dan nilai yang diketahui), bukan oleh file digest terpisah. Mengubah byte fixture mana pun tanpa mengubah ekspektasi test akan menggagalkan suite pada platform mana pun.

## 3. Membuat dan memperbarui fixture

Perubahan fixture tanpa alasan terdokumentasi dilarang: setiap perubahan harus menyebut alasan (kontrak format berubah, bug pada fixture lama, atau bump versi yang memang mengikat seperti `min_runtime_version`), disertai pembaruan ekspektasi test dalam commit yang sama.

Fixture polyglot diregenerasi hanya dengan exporter terpaku:

```bash
# Toolchain terpaku (tercatat di header export_artifact.py):
# CPython 3.14.5, PyTorch 2.12.0 (CPU), safetensors 0.7.0
python tools/polyglot-python-export/export_artifact.py --output src/registry/testdata/polyglot-python
go test ./src/registry/ ./src/polyglot/
git diff src/registry/testdata/polyglot-python   # tinjau: hanya field yang dimaksud yang berubah
```

Exporter menulis JSON dengan LF eksplisit dan kunci terurut, tensor dalam urutan terurut, dan tanpa nilai waktu dinding; optimizer state simulasi sengaja **tidak** diserialisasi dan hanya dilaporkan pada conversion report. Setelah regenerasi, tokenizer harus tetap 226 byte dan tidak boleh ada diff pada `weights.safetensors` kecuali nilai tensor memang berubah secara disengaja. Contoh nyata: bump rilis 0.2.6 mengubah persis satu baris (`min_runtime_version`) pada manifest.

Fixture checkpoint PyTorch diregenerasi hanya dengan converter terpaku (TASK_40):

```bash
# Toolchain terpaku (tools/pytorch-checkpoint-converter/requirements.lock):
# CPython 3.14.5, torch 2.12.0+cpu, safetensors 0.7.0, numpy 2.4.6, packaging 25.0
tools/pytorch-checkpoint-converter/.venv/Scripts/python -m pip install -r tools/pytorch-checkpoint-converter/requirements.lock
tools/pytorch-checkpoint-converter/.venv/Scripts/python tools/pytorch-checkpoint-converter/make_fixtures.py --output src/interop/testdata/pytorch-checkpoint
go test ./src/interop/ -run 'TestT402|TestT401'
tools/pytorch-checkpoint-converter/.venv/Scripts/python -m unittest discover -s tools/pytorch-checkpoint-converter -p 'test_*.py'
git diff src/interop/testdata/pytorch-checkpoint   # tinjau: hanya nilai tensor/fixture yang dimaksud yang berubah
```

`make_fixtures.py` menulis sumber sintetis kecil, menormalkan `serialization_id` pada arsip `torch.save` agar digest sumber deterministik, lalu menjalankan converter yang sama dengan yang dipakai operator dua kali dan gagal bila kedua run tidak identik byte demi byte. Record konversi tidak pernah diedit manual: perubahan toolchain atau nilai tensor mengharuskan regenerasi penuh dan pembaruan ekspektasi payload terpin pada `pytorch_conversion_fixture_test.go` dalam perubahan yang sama.

Fixture framework (TASK_40 T40.3) diregenerasi dengan venv terpin masing-masing (`tools/tensorflow-checkpoint-converter/`, `tools/jax-checkpoint-converter/`, `tools/mlx-checkpoint-converter/`; perintah lengkap di README tiap direktori):

```bash
tools/tensorflow-checkpoint-converter/.venv/Scripts/python tools/tensorflow-checkpoint-converter/make_fixtures.py --output src/interop/testdata/tensorflow-checkpoint
tools/jax-checkpoint-converter/.venv/Scripts/python tools/jax-checkpoint-converter/make_fixtures.py --output src/interop/testdata/jax-checkpoint
tools/mlx-checkpoint-converter/.venv/Scripts/python tools/mlx-checkpoint-converter/make_fixtures.py --output src/interop/testdata/mlx-checkpoint
go test ./src/interop/ -run 'TestT403'
git diff src/interop/testdata/tensorflow-checkpoint src/interop/testdata/jax-checkpoint src/interop/testdata/mlx-checkpoint
```

Catatan regenerasi: checkpoint TF V2 dan paket MLX deterministik byte demi byte pada toolchain terpin; direktori Orbax **tidak** deterministik antar-save (id file OCDBT acak), sehingga regenerasi JAX menghasilkan instans sumber + record baru (record ID berubah) sementara nilai payload terpin di `framework_conversion_fixture_test.go` tetap sama. Seperti fixture PyTorch, record tidak pernah diedit manual.

Fixture golden biner lain selain polyglot dan pytorch-checkpoint tidak memiliki generator; perbaikannya adalah edit biner yang disengaja oleh pemilik paket, disertai: (1) alasan pada pesan commit, (2) ekspektasi test yang diperbarui pada commit yang sama, dan (3) suite paket yang hijau pada minimal satu platform sebelum push. File bernama hash konten tidak boleh diganti isinya sambil mempertahankan nama lama.

## 4. Pemisahan dari data benchmark

- Input benchmark berada di `tools/pytorch-benchmark/inputs/` (`go-reference-results.json`, `go-simd-results.json`) dan hasil laporannya di `tools/pytorch-benchmark/results.json` serta `performance-report.json`; baseline publik diringkas di `docs/public/guides/PERFORMANCE_BASELINES.md`.
- Tidak ada test fungsional yang membaca file-file benchmark tersebut, dan tidak ada benchmark yang membaca `testdata/` paket sebagai input kinerja. Mencampur keduanya akan merusak kedua jaminan: integritas test dan reproduktibilitas angka.
