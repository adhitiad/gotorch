# Paket `workflow`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/workflow`

## Ringkasan

`workflow` menyediakan definisi workflow bertipe yang immutable, validasi dan
pengurutan DAG yang deterministik, serta engine eksekusi lokal in-process
dengan budget per-run, branching, repeat terbatas, trace event, dan
pembatalan. Eksekusi model, retrieval, dan tool disediakan handler aplikasi;
engine tidak memiliki parser model maupun kernel.

## Pemakaian

```go
package main

import (
	"context"
	"fmt"

	"github.com/adhitiad/gotorch/src/workflow"
)

func main() {
	def := &workflow.Definition{
		Name:    "greet",
		Version: "1",
		Nodes: []workflow.Node{
			{
				ID: "up", Kind: workflow.NodeTransform, Version: "1", OutputType: "string",
				Handler: workflow.TransformFunc(func(in workflow.NodeInput) (any, error) {
					return in.WorkflowInput.(string) + "!", nil
				}),
			},
			{
				ID: "resp", Kind: workflow.NodeResponse, Version: "1",
				DependsOn: []string{"up"}, InputType: "string", Handler: workflow.ResponseHandler,
			},
		},
	}
	run, err := workflow.NewEngine().Run(context.Background(), def, "hello", workflow.RunOptions{})
	if err != nil {
		panic(err)
	}
	fmt.Println(run.Result) // hello!
}
```

## Kontrak

- `Definition.Validate` menolak ID node rangkap, kind/dependensi tak dikenal,
  node tanpa handler, ketidakcocokan tipe antara `OutputType` produser dan
  `InputType` konsumen, gating `When` yang tidak valid, repeat di bawah 1,
  dan siklus dependensi.
- `TopologicalOrder` deterministik: dari node yang siap, ID terkecil
  (leksikografis) berjalan lebih dulu.
- Node dengan `When` hanya berjalan bila node condition (wajib tercantum di
  `DependsOn`) menghasilkan bool yang diharapkan; selain itu node dilewati
  dan dependensinya terlihat sebagai `nil` di hilir.
- `Repeat.Count` membatasi iterasi per node; setiap iterasi dihitung sebagai
  satu step dan model call direservasi secara atomik sebelum handler jalan.
- Budget (`MaxSteps`, `MaxModelCalls`, `MaxTokens`, `MaxElapsed`,
  `MaxConcurrent`, `MaxOutputBytes`) menghentikan run dengan error yang
  membungkus `errs.ErrResourceExhausted`. Node model dapat mengembalikan
  `ModelResult` untuk melaporkan pemakaian token.
- Kegagalan handler dikembalikan sebagai `*RunError` (ID node + step) yang
  membungkus penyebabnya; pembatalan konteks menghasilkan status run dibatalkan.
- `Start`/`Resume` me-checkpoint state run di batas node: node yang selesai
  tidak dijalankan ulang, counter bersifat kumulatif, amplop checkpoint
  berversi skema dan terverifikasi digest, dan tenant yang tidak cocok
  ditolak. `CheckpointStore` in-memory menyimpan checkpoint terbaru per
  tenant+run (histori dapat dikonfigurasi) dan run selesai menghapus
  checkpointnya. Output node pada run yang di-checkpoint harus dapat
  diserialisasi JSON.

- Tool berada di `ToolRegistry` dengan kontrak bertipe (nama/versi, tipe
  input/output, kapabilitas dan scope secret wajib, timeout, konkurensi,
  batas hasil, kelas idempotency). `ToolPolicy` per-run meng-allowlist tool
  dan memberikan kapabilitas/scope/tenant; panggilan tak terdaftar atau tak
  terotorisasi ditolak sebelum handler jalan. Retry hanya diizinkan untuk
  tool `retry_safe`/`keyed`, rate limit per-tool dan validasi output
  ditegakkan, dan handler berjalan in-process — registry adalah gerbang
  policy, bukan sandbox. `HTTPToolHandler` hanya berbicara https ke host
  yang di-allowlist dengan respons terbatas.

- Streaming dan inspeksi: `Engine.Stream` menjalankan workflow di background dan meneruskan setiap trace event lewat channel berbatas (`RunStream`, dapat dibatalkan via `RunStream.Cancel`); `Definition.Inspect` dan `Run.Inspect` mengembalikan ringkasan struktural tanpa payload. Event berkategori (`node` start/finish/skipped/error per kind — model, retrieval, tool, transform — ditambah penolakan `budget` dan event `terminal`; segmen yang di-pause berakhir dengan event `paused`), dan `TraceEvent.SafeLogLine` hanya mencetak field struktural: prompt, dokumen, argumen tool, output model, dan rahasia tidak pernah muncul di event, inspection, atau baris log aman secara default. Contoh runnable: `go run ./cmd/examples workflow`.
- Tanggung jawab lokal dan multi-tenant: engine berjalan in-process tanpa jaringan atau layanan terhost; handler, checkpoint store, dan embedder adalah adapter aplikasi. Identitas tenant dipasok pemanggil (`RunOptions.TenantID` / `ToolPolicy.TenantID`) dan ditegakkan engine/registry, tetapi autentikasi, penyediaan rahasia, dan pilihan persistensi tetap tanggung jawab aplikasi.

## Batasan

- Paket ini adalah inti graf/engine dengan checkpoint/resume dan registry/
  policy tool (TASK_16 T16.1–T16.3). Binding ingestion/retrieval RAG
  (T16.4–T16.6) belum menjadi bagian paket ini.
- Loop adalah repeat terbatas yang di-unroll per node, bukan back-edge graf;
  dependensi siklik selalu ditolak.
- Budget run menghitung sumber daya level workflow (step, token, estimasi
  byte output); budget ini bukan pengganti akuntansi byte `memory.Budget`
  di dalam eksekusi model/sesi.
- `MaxConcurrent` di atas 1 menjalankan node per level secara paralel;
  nomor urut trace tetap deterministik per event, tetapi urutan pemanggilan
  callback `OnEvent` dapat berbeda dari urutan nomor.

## Lihat juga

- [Paket `inference`](inference.md)
- [Paket `memory`](memory.md)
- [Paket `storage`](storage.md)
- [Model memori](../../guides/MEMORY_MODEL.md)
