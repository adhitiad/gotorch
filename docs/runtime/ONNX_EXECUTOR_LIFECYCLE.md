# ONNX Executor: Ownership dan Lifecycle — T25.5

> **Status:** Kontrak final per 9 Desember 2026 (T25.5), sesuai implementasi di `src/interop/onnx_execute.go` dan suite `src/interop/onnx_lifecycle_test.go`.
> **Checklist kanonis:** [TASK_25.md](../internal/planning/TASK_25.md) bagian T25.5.
> **Terkait:** [BACKEND_VALIDATION.md](../release/BACKEND_VALIDATION.md), [TEST_FIXTURES.md](../release/TEST_FIXTURES.md).

Dokumen ini menetapkan kepemilikan dan lifecycle `ONNXExecutor` secara eksplisit — termasuk keputusan arsitektur bahwa satu executor **aman dipakai bersamaan tetapi eksekusi diserialisasi** (single-flight), bukan executor tanpa kontrak yang perilakunya hanya dapat ditebak dari implementasi.

## 1. Model kepemilikan (audit)

Executor (`src/interop/onnx_execute.go`) memegang tiga hal: pointer model, backend komputasi, dan mutex plus flag tertutup. Nilai per-run tidak lagi disimpan antar-Run (lihat §4).

Tensor di repository ini memakai model handle ber-refcount di atas storage (`storage.Storage`): `Tensor.Retain()` menghasilkan handle baru yang berbagi alokasi yang sama dengan lifecycle `Close` yang independen, dan `Tensor.Close()` idempotent melepaskan satu handle. Tidak ada pemilik tunggal atas sebuah storage; setiap handle yang di-retain wajib di-close tepat satu kali oleh pemilik handle tersebut. Seluruh kontrak di bawah dibangun di atas primitif itu.

| Komponen | Pemilik | Aturan transfer |
|---|---|---|
| Model (`*ONNXModel`) dan tensor initializer di dalamnya | **Pemanggil** yang membuat model | Executor meminjam model apa adanya (tidak di-clone). Pemanggil wajib menjaga model dan initializer tetap valid dan tidak berubah selama executor masih dipakai. Executor me-retain initializer hanya selama satu Run dan melepaskannya sebelum Run kembali. |
| Backend (`compute.Backend`) | **Pemanggil** | Dipinjam; semua panggilan terjadi di bawah mutex executor, sehingga backend hanya perlu aman untuk penggunaan sekuensial. `compute.NewReferenceCPUBackend` memenuhi syarat ini (field pekerja immutable setelah konstruksi). |
| Tensor input per-Run | **Pemanggil** | Executor me-retain setiap input graf ke toko nilai lokalnya, dan menutup handle retained itu pada akhir Run — sukses, gagal di tengah graf, maupun dibatalkan context. Handle asli pemanggil tidak pernah ditutup executor. |
| Nilai intermediate antar-node | **Executor, per-Run** | Tensor output node dibuat baru untuk setiap node dan hanya hidup di toko nilai lokal Run tersebut. Ditutup oleh cleanup Run pada semua jalur keluar. |
| Tensor output graf | **Pemanggil** | Yang dikembalikan Run adalah handle `Retain()` baru milik pemanggil. Pemanggil wajib menutupnya (seperti didokumentasikan Run sejak awal). Handle lokal executor atas storage yang sama ditutup oleh cleanup Run; storage tetap hidup selama handle pemanggil belum ditutup. |
| Toko nilai (`values`) | **Executor, per-Run** | Dibuat baru di awal setiap Run, diisi dari retained input/initializer dan output node, lalu dibersihkan pada akhir Run. Tidak ada nilai yang terbawa ke eksekusi berikutnya. |

Tidak ada cache antar-Run di executor (tidak ada `sync.Pool` dan tidak ada memoisasi bentuk/opset di jalur eksekusi ini — registry operator adalah tabel statis tingkat paket yang read-only). Karena tidak ada yang disimpan antar-Run selain referensi model dan backend, tidak ada referensi ke resource yang sudah dilepaskan yang dapat tertinggal.

## 2. Lifecycle

```text
NewONNXExecutor ──► Ready ──Run (berulang, aman)──► Ready
                      │
                      └── Close ──► Closed (terminal, idempotent)
                                        Run ──► ErrInvalidState
```

- **Ready:** Run dapat dipanggil berulang kali, termasuk setelah Run sebelumnya gagal (bentuk salah, operator tidak didukung, context batal). Kegagalan Run tidak mengubah keadaan executor selain membiarkan hasil gagal itu tidak terpakai: toko nilai per-Run dibuang seluruhnya.
- **Closed:** `Close` bersifat terminal dan idempotent (panggilan kedua dst. adalah no-op sukses). `Run` setelah `Close` gagal dengan `ErrInvalidState` yang dapat diuji dengan `errors.Is`. `Close` yang berlari bersamaan dengan `Run` saling menunggu melalui mutex yang sama: Run yang sedang berjalan menyelesaikan eksekusinya terlebih dahulu, Run berikutnya pada goroutine lain gagal dengan `ErrInvalidState`. Tidak ada deadlock karena urutan penguncian selalu mutex executor → mutex tensor/storage di dalamnya, dan tidak ada jalur sebaliknya.
- **Pembuatan/penghancuran berulang** didukung: membuat executor, menjalankan model, menutup output, menutup executor, lalu mengulang dari awal adalah pola yang diuji (20 iterasi).

## 3. Concurrency dan thread safety

Kontrak yang dipilih (dari dua pilihan yang valid pada catatan tugas): **executor aman dipakai bersamaan; eksekusinya diserialisasi.**

- Satu mutex internal menserialisasi seluruh `Run` dan `Close`. Ini bukan optimasi dan bukan omisi: toko nilai per-Run berbasis nama tensor dan backend bersama memang mengasumsikan satu eksekusi aktif pada satu waktu, dan serialisasi membuatnya benar tanpa menyalin model atau backend per goroutine.
- Konsekuensinya: throughput satu executor adalah throughput satu eksekusi pada satu waktu; paralelisme dicapai dengan beberapa executor (mis. satu per worker), yang masing-masing bebas berjalan bersamaan atas model yang sama selama pemanggil tidak memutasi model/initializer di tengah jalan.
- Backend custom yang diberikan pemanggil harus aman untuk panggilan sekuensial dari goroutine mana pun (executor tidak menjamin backend-nya dipanggil hanya dari goroutine pemilik). Backend referensi bawaan memenuhi syarat ini.
- Bila backend utama tidak mendukung invokasi konkret sebuah node (mis. MatMul batched rank≥3 pada backend yang hanya mendukung rank-2), executor jatuh ke backend referensi Pure Go internal secara eksplisit dan menaikkan `FallbackCount()`; kegagalan eksekusi runtime tidak pernah diulang diam-diam (T25.6, lihat [BATCHED_MATMUL.md](../backend/BATCHED_MATMUL.md)).
- Setiap Run mengisolasi input, intermediate, dan output-nya: dua Run bersamaan (terserialisasi) tidak saling melihat nilai, dan output Run yang lebih awal tetap valid dan tidak berubah setelah Run berikutnya selesai — diuji secara eksplisit.

## 4. Cacat yang ditemukan audit dan perbaikannya

Audit T25.5 pada implementasi awal menemukan cacat lifecycle berikut, semuanya diperbaiki dalam implementasi yang didokumentasikan di sini (test lama interop dan inference tetap hijau):

1. **Kebocoran handle retained per-Run.** `Run` me-retain input dan initializer ke peta `values` yang dipertahankan antar-Run; penimpaan entri pada Run berikutnya membuang handle lama tanpa `Close`, sehingga refcount storage naik tanpa pernah turun (alokasi tidak pernah bebas selama proses hidup).
2. **Aliasing output.** Output yang dikembalikan adalah pointer handle internal executor yang sama, sehingga pemanggil yang menutup output menutup handle executor, dan sebaliknya `Close` executor menginvalidasi output yang belum dibaca pemanggil.
3. **State basi antar-Run.** Nilai intermediate dari Run yang gagal tetap berada di peta dan berpotensi terbaca sebagai output Run berikutnya yang juga gagal menghasilkan nama itu.
4. **Kontrak tidak dinyatakan.** Perilaku Run-setelah-Close (diam-diam dapat dipakai lagi), keselamatan konkurensi (hanya tersirat dari mutex), dan tanggung jawab penutupan initializer tidak terdokumentasi; komentar `Close` bahkan menyebut Retain terjadi di konstruktor padahal terjadi di `Run`.

Perbaikan: toko nilai dibuat baru per-Run dengan cleanup `defer` yang menutup setiap handle lokal tepat satu kali pada semua jalur keluar; output dikembalikan sebagai `Retain()` milik pemanggil (handle yang sudah di-retain dibersihkan bila Retain output berikutnya gagal); flag `closed` membuat `Close` terminal dan terdeteksi; komentar kode dan dokumen ini menyatakan kontraknya.

## 5. Resource management

- **Alokasi per-Run:** tensor output node dialokasikan baru lewat `tensor.NewTensor` (heap storage, `CGO_ENABLED=0` dapat dibangun) dan ditutup oleh cleanup Run; tidak ada pool yang menyimpan referensi antar-Run.
- **Cleanup pada error dan pembatalan:** jalur gagal di dalam node (operator tidak didukung, bentuk salah, atribut tak diizinkan) menutup tensor output yang sempat dibuat sebelum kembali; jalur gagal di `Run` mencakup input/initializer retained dan intermediate yang sudah terbentuk. Pembatalan context diperiksa di antara node; kernel compute juga menerima context yang sama.
- **Pengukuran repeated-run:** `TestONNXExecutorRepeatedRunMemoryBounded` menjalankan 100 eksekusi model 256×256 (~256 KiB per tensor) setelah warmup, dengan GC sebelum pengukuran kedua ujung. Hasil lokal 9 Desember 2026: `HeapAlloc` bergerak dari 890008 menjadi 641080 byte (delta −248928 byte) — tidak ada pertumbuhan yang tertahan; asersi test memakai batas longgar 16 MiB yang tetap akan gagal oleh kebocoran retain lama (±256 KiB per iterasi tertahan).
- **Keseimbangan retain/release** dibuktikan mekanis oleh counting storage pada test: 20 Run menghasilkan tepat 20 Retain dan 20 Release untuk input maupun initializer, sebelum handle asli pemanggil ditutup.

## 6. Bukti pengujian

Suite `src/interop/onnx_lifecycle_test.go` (dijalankan sebagai bagian dari `go test ./src/interop/` dan suite race Linux pada pipeline rilis):

| Test | Membuktikan |
|---|---|
| `TestONNXExecutorRepeatedRunsIsolated` | Output Run-1 tidak berubah oleh Run-2; menutup output milik pemanggil tidak merusak executor |
| `TestONNXExecutorRetainBalance` | Retain/Release seimbang per Run untuk input dan initializer (counting storage) |
| `TestONNXExecutorCloseSemantics` | Close idempotent; output tetap valid setelah Close; Run-setelah-Close = `ErrInvalidState` |
| `TestONNXExecutorFailureRecovery` | Gagal bentuk dan context batal tidak meninggalkan state; executor dapat dipakai lagi |
| `TestONNXExecutorCreateDestroyLoop` | 20× buat→run→tutup tanpa kegagalan |
| `TestONNXExecutorConcurrentRuns` | 8 goroutine × 10 Run, seluruh output benar |
| `TestONNXExecutorConcurrentClose` | Close di tengah Run bersamaan berhenti bersih tanpa error selain `ErrInvalidState`, tanpa deadlock |
| `TestONNXExecutorRepeatedRunMemoryBounded` | Heap tidak tumbuh setelah 100 repeated runs tensor 256 KiB |

Race detector lokal pada mesin Windows saat laporan ini ditulis tidak dapat menautkan binary test (linker zig cc kehilangan library `synchronization`), sehingga bukti race untuk suite ini bertumpu pada job race Linux di pipeline (verifier rilis menjalankan `go test -race ./...` pada runner Linux, yang mencakup paket interop) — keterbatasan lingkungan lokal ini dinyatakan apa adanya dan tidak disembunyikan.

## 7. Contoh pemakaian yang benar

```go
executor, err := interop.NewONNXExecutor(model, compute.NewReferenceCPUBackend())
if err != nil { /* ... */ }
defer executor.Close()

for _, input := range inputs {
	outputs, err := executor.Run(ctx, map[string]*tensor.Tensor{"x": input})
	if err != nil { /* executor tetap dapat dipakai untuk Run berikutnya */ }
	for _, out := range outputs {
		// baca out di sini
		_ = out.Close() // milik pemanggil; executor tidak menutupnya
	}
}
```

## 8. Pemetaan terhadap acceptance criteria T25.5

- [x] Executor berhasil menjalankan model yang sama berulang kali — suite lifecycle, termasuk 100 Run terukur memori dan 20 siklus buat/hancur.
- [x] Tidak ada kebocoran memori yang tidak dapat dijelaskan — keseimbangan Retain/Release terbukti mekanis; delta heap repeated-run negatif setelah GC.
- [x] Tidak ada stale state antar-eksekusi — toko nilai per-Run yang baru (§1, §4); diuji pada recovery dan isolasi.
- [x] Input dan output tetap terisolasi — output adalah handle retained milik pemanggil; diuji terhadap Run berikutnya dan terhadap Close executor.
- [x] Error tidak menyebabkan resource tertinggal — cleanup `defer` pada semua jalur Run; diuji pada gagal bentuk dan context batal.
- [x] Cleanup berjalan sesuai kontrak lifecycle — `Close` terminal/idempotent, tidak ada yang tertahan antar-Run untuk dibersihkan Close.
- [x] Tidak ada data race pada pola penggunaan yang dinyatakan thread-safe — kontrak serialisasi dinyatakan; test konkurensi lulus lokal, race detector dibuktikan oleh job race Linux pipeline (keterbatasan lokal dinyatakan di §6).
- [x] Penggunaan memori tetap terkendali dalam pengujian jangka panjang — test bounded 100 Run dengan tensor 256 KiB (§5–§6).
- [x] Dokumentasi lifecycle sesuai dengan implementasi aktual — dokumen ini ditulis dari kode hasil perbaikan, bukan dari niat awal.
