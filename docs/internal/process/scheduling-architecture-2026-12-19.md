# Catatan Arsitektur Penjadwalan: Work-Stealing & CUDA Streams (2026-12-19)

Konteks: permintaan roadmap item 4 — "Multi-threading Work-Stealing: thread
pool khusus yang menarik tugas komputasi antar core tanpa bergantung pada
scheduler Go" dan "CUDA Stream Management: objek stream terhubung ke task
sehingga forward/backward asinkron sesuai DAG". Catatan ini merekam mengapa
permintaan harfiah tidak dapat dipenuhi dalam koridor GoTorch, apa yang
diimplementasikan sebagai gantinya, dan status jujur CUDA streams.

## Keputusan 1 — Scheduler Go runtime TIDAK diganti

1. **Scheduler Go adalah work-stealing scheduler.** Go runtime memplex
   goroutine ke core lewat run-queue per-P + antrean global + pencurian tugas
   antar-P saat queue lokal kosong. "Menggantikan scheduler Go" dengan pool
   thread statis justru regresi: kehilangan M:N scheduling, preemption
   async, dan integrasi GC.
2. **Pure Go tidak dapat membuat OS thread.** Satu-satunya jalan adalah cgo
   (melanggar kontrak zero-CGO GoTorch — AGENTS.md §1/§5) atau syscall
   platform-specific yang rapuh (melanggar portabilitas Windows AMD64 +
   Linux AMD64/ARM64).
3. **Disiplin yang diwajibkan AGENTS.md sudah terpenuhi**: bounded goroutine
   (`src/scheduler` pool tetap + antrean terbatas, `compute.ExecutionPolicy`,
   `compiler.MaxWorkers`), tidak pernah mutasi `GOMAXPROCS` diam-diam,
   koordinasi worker Go dengan thread BLAS lewat formula budget bersama.
4. **Bottleneck konkurensi riil** beban numerik Go bukan scheduler, melainkan
   memory bandwidth, alokasi/GC, dan kontensi thread BLAS — ditangani di
   `src/memory`, `src/scheduler`, dan policy compute, bukan di lapisan
   penjadwalan goroutine.

## Keputusan 2 — Penjadwalan DAG event-driven (`RunParallelEventDriven`)

`RunParallel` (wave-based, level-synchronous) memiliki wave barrier: step
lambat dalam satu wave menahan pelepasan SEMUA dependennya sampai wave itu
selesai. Pada DAG tidak beraturan ini paralelisme terbuang.

`src/compiler/parallel_event.go` menambahkan mode penjadwalan baru:

- **Dispatch berbasis penyelesaian**: dependen di-dispatch begitu producer
  terakhirnya selesai — tanpa barrier wave.
- **Pool worker persisten terbatas**: `Min(MaxWorkers, len(steps))` goroutine
  menarik tugas siap dari antrean bersama (pull-based). Tidak ada spawn
  goroutine per grup seperti wave.
- **Penamaan jujur**: ini distribusi kerja pull — analog efek work-stealing
  untuk tugas tanpa afinitas (worker idle selalu mengambil tugas siap
  berikutnya). Ini BUKAN work-stealing literal per-thread deque: tidak ada
  lokalitas/afinitas tugas di scheduler ini, sehingga deque per-worker hanya
  menambah kompleksitas tanpa manfaat terukur.
- **Jaminan diwarisi** (diuji paritas dengan serial/wave di
  `parallel_event_test.go`): batas konkurensi `MaxWorkers`, edge dependensi
  data + rantai side-effect (urutan side-effect tetap urutan plan),
  pembatalan lewat context turunan, deteksi siklus, pembungkusan error
  identik, dan `closeProducedTensors` pada jalur gagal.
- **Perbedaan terdokumentasi**: hasil streaming dalam urutan penyelesaian
  (bukan per grup wave; jalur error bersifat best-effort); pemilihan error
  (abort plan-level > error natural indeks terkecil > error pembatalan);
  antrean siap/hasil berkapasitas `len(steps)` sehingga pengiriman tidak
  pernah memblokir (bebas deadlock).

**Bukti kuantitatif** (Windows AMD64, AMD Ryzen 5 5600G, Go 1.27.x,
executor sintetis busy-work — mengukur penjadwalan, bukan komputasi kernel;
`src/compiler/parallel_event_bench_test.go`, `-benchtime=1s -count=3`,
median):

| Bench | ns/op | B/op | allocs/op |
|---|---|---|---|
| `StragglerWave` (1 step berat + rantai 60 light, workers=2) | ~4.130.000 | 154.335 | 1042 |
| `StragglerEvent` (DAG sama) | ~2.221.000 | 152.418 | 686 |
| `UniformWave` (rantai light murni) | ~1.957.000 | 152.808 | 1033 |
| `UniformEvent` (rantai light murni) | ~1.958.000 | 151.471 | 680 |

Straggler: **~1,9x lebih cepat** (wave barrier menahan rantai 60 step sampai
step berat selesai; event-driven menjalankan rantai secara tumpang tindih).
Uniform: identik (tidak ada regresi pada DAG yang memang sekuensial). Alokasi
turun ~34% (tanpa spawn per grup). Paritas hasil serial/wave/event diuji
bit-identik (`TestEventDrivenParityWithSerialAndWave`) plus tes failure/
cancellation/siklus/side-effect/worker-bound/results-channel
(`parallel_event_test.go`, `parallel_event_plan_test.go`; stress `-count=30`
lokal lulus; `-race` dijalankan di Linux CI — host Windows ini tidak punya
linker race).

## Keputusan 3 — CUDA streams: kontrak saja, tanpa klaim fisik

1. **Hardware**: host ini AMD Radeon iGPU — tidak ada GPU NVIDIA. Stream CUDA
   fisik tidak dapat diverifikasi di lingkungan ini.
2. **Kontrak eksplisit**: `src/gpu/cuda` sudah menyatakan dalam package doc
   bahwa ia tidak memuat CUDA SDK, tidak memanggil driver NVIDIA, dan tidak
   mengeksekusi kernel fisik. Menambah "stream management" fisik di sana akan
   menjadi klaim palsu.
3. **Zero-CGO**: akses CUDA driver API membutuhkan cgo. Jalur GPU fisik
   zero-CGO GoTorch adalah Vulkan (`src/gpu/vulkan`, lazy-load
   `vulkan-1.dll`), dan kontrak `gpu.Stream` SUDAH ada
   (`src/gpu/runtime.go`) dengan implementasi Vulkan berbasis queue.
4. **Semantik asinkron DAG** yang diminta pengguna diwujudkan di lapisan
   scheduler CPU (Keputusan 2): task terkait DAG dieksekusi asinkron dengan
   ordering dependensi — bukan di lapisan driver GPU.

## Tindak lanjut (belum dikerjakan, tercatat agar tidak hilang)

1. Wiring `RunParallelEventDriven` ke `Session` (opsi `SessionConfig`) —
   saat ini `Session.Parallel` masih memakai `RunParallel` (wave).
2. Binding step compiler ke `gpu.Stream` untuk eksekusi GPU asinkron —
   kontrak-level + hardware-gated test; eksekusi fisik Vulkan compute di host
   ini masih terblok crash ICD AMD pada `vkAllocateCommandBuffers`/
   `vkAllocateDescriptorSets` (lihat catatan progres TASK_3 P6, 2026-12-19).
3. Race test Linux CI untuk `parallel_event.go` (source of truth race).

## Verifikasi perubahan ini

- `go test ./src/compiler -count=1` PASS; `go test ./src/compute -count=1`
  PASS; stress `-run TestEventDriven -count=30` PASS.
- `go vet ./src/compiler` PASS; `gofmt -l` bersih; file baru < 395 baris.
- Benchmark di atas direproduksi dengan
  `go test ./src/compiler -run '^$' -bench 'BenchmarkStraggler|BenchmarkUniform' -benchtime=1s -count=3`.
- Belum di-commit (tidak ada instruksi commit dari pemilik pada sesi ini).