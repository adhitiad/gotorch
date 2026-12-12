# Paket `interop`

> Status: `Implemented` — matriks kompatibilitas, pertukaran Safetensors/native/ONNX, metadata Hugging Face dan pemuatan bobot sharded, perakitan decoder-only dengan ekspor/pemuatan model bundle, compatibility manifests, serta manifest artefak/tensor bersama dengan adapter bawaan SafeTensors/GGUF/native/ONNX tersedia · Import: `github.com/adhitiad/gotorch/src/interop`

## Ringkasan

`interop` mendefinisikan format yang dikenal, matriks operator/dtype, pembatas sumber daya, reader/writer Safetensors, format native berversi, impor/ekspor ONNX, parser config Hugging Face, dan kontrak artefak model bersama yang diimplementasikan oleh adapter format. Semua file eksternal diperlakukan sebagai data tidak tepercaya dan dibaca dengan batas eksplisit.

## Pemakaian yang tersedia

```go
package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	if err := interop.ValidateMatrix(); err != nil {
 panic(err)
	}
	fmt.Println(interop.Summary())

	if err := interop.ValidateDType(interop.FormatSafetensors, "F32"); err != nil {
 panic(err)
	}
	mapping, ok := interop.LookupOperator("Add", 13)
	fmt.Println(ok, mapping.Status, mapping.SupportsDType(dtype.Float32))

	limits := interop.DefaultSafetensorsLimits()
	weight, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
 panic(err)
	}
	defer weight.Close()

	path := filepath.Join(os.TempDir(), "gotorch-contoh.safetensors")
	entries := []interop.SafetensorsWriteEntry{{Name: "fc.weight", Tensor: weight}}
	if err := interop.WriteSafetensorsFile(path, entries, map[string]string{"format": "contoh"}, limits); err != nil {
 panic(err)
	}

	file, err := interop.ReadSafetensorsFile(path, limits)
	if err != nil {
 panic(err)
	}
	meta, found := file.Metadata("fc.weight")
	fmt.Println(file.Names(), meta, found)
	restored, err := file.Tensor("fc.weight")
	if err != nil {
 panic(err)
	}
	defer restored.Close()

	var limitErr *interop.ResourceLimitError
	small := limits
	small.MaxTensors = 0
	if err := interop.WriteSafetensorsFile(path, entries, nil, small); errors.As(err, &limitErr) {
 fmt.Println("ditolak:", limitErr.Limit)
	}
}
```
### Impor/ekspor ONNX

Contoh berikut membuat graph ONNX kecil, menuliskannya, mengimpornya kembali, lalu mengekspornya lagi.

```go
package main

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/interop"
	"github.com/adhitiad/gotorch/src/tensor"
)

func main() {
	model, err := interop.NewONNXModel(8, 13, "contoh")
	if err != nil {
 panic(err)
	}
	defer model.Close()

	weight, err := tensor.From([]float32{2, 3}, 2)
	if err != nil {
 panic(err)
	}
	defer weight.Close()
	if err := model.SetInitializer("w", weight); err != nil {
 panic(err)
	}
	if err := model.AddInput(interop.ONNXValueInfo{Name: "x", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
 panic(err)
	}
	if err := model.AddOutput(interop.ONNXValueInfo{Name: "y", DType: dtype.Float32, Shape: []int64{2}}); err != nil {
 panic(err)
	}
	if err := model.AddNode(interop.ONNXNode{Name: "add", OpType: "Add", Inputs: []string{"x", "w"}, Outputs: []string{"y"}}); err != nil {
 panic(err)
	}

	data, err := interop.MarshalONNX(model)
	if err != nil {
 panic(err)
	}
	path := filepath.Join(os.TempDir(), "gotorch-contoh.onnx")
	if err := os.WriteFile(path, data, 0o644); err != nil {
 panic(err)
	}

	imported, err := interop.ImportONNX(path, interop.DefaultONNXLimits())
	if err != nil {
 panic(err)
	}
	defer imported.Close()
	exportPath := filepath.Join(os.TempDir(), "gotorch-contoh-ekspor.onnx")
	if err := interop.ExportONNX(exportPath, imported); err != nil {
 panic(err)
	}
	fmt.Println("onnx nodes:", len(imported.Nodes), "exported:", filepath.Base(exportPath))
}
```

## Kontrak yang sudah berlaku

- `Format` yang dikenal: `FormatONNX`, `FormatSafetensors`, `FormatNative`, `FormatHuggingFace`. `SupportStatus`: `StatusPlanned`, `StatusExperimental`, `StatusSupported`, `StatusUnsupported`.
- `ValidateMatrix` memastikan matriks internal konsisten; `Summary` merangkum jumlah entri per format dan status.
- `LookupOperator` dan `ValidateOperator` memakai nama operator, opset, dan dtype; `OpsetOpen` berarti tidak ada batas atas.
- `DefaultSafetensorsLimits` membatasi ukuran file/header, jumlah tensor, rank, elemen, dan string. `ResourceLimitError` dapat dikenali lewat `errors.As` atau `IsResourceLimit`.
- Reader menolak header malformed, duplikat nama, dtype tidak dikenal, dan rentang di luar file. `Tensor(name)` mengembalikan tensor baru milik pemanggil.
- Writer menuliskan metadata JSON dengan batas yang sama; metadata pengguna disimpan di bawah kunci `__metadata__`.
- `MarshalNative`, `ParseNative`, `ReadNativeFile`, dan `WriteNativeFile` menyediakan format native berversi dengan digest integritas.
- `NewONNXModel`, `SetInitializer`, `AddInput`, `AddOutput`, `AddNode`, `MarshalONNX`, `ImportONNX`, dan `ExportONNX` tersedia dengan `ONNXLimits` dan batas eksplisit.
- `ReadHuggingFaceConfigFile`, `ParseHuggingFaceConfig`, dan `ResolveHuggingFacePlan` memetakan config/metadata generation ke arsitektur terdaftar.
- `ParseSafetensorsIndex`, `ReadSafetensorsIndexFile`, dan `LoadSafetensorsWeights` menyediakan indeks shard Safetensors dan pemuatan bobot dengan batas, diagnostik kunci hilang/tidak terduga, serta pemetaan deterministik.
- `BuildAndLoadDecoderOnlyModel`, `BuildAndLoadDecoderOnlyModelFromDirectory`, `ExportDecoderOnlyModel`, dan `LoadModelBundle` merakit serta melakukan round-trip model bundle decoder-only (config, bobot, aset tokenizer, adapter LoRA opsional, `model-manifest.json`) untuk layout llama/mistral/qwen2 yang dinyatakan.
- `ParseModelCompatibilityManifest`, `ReadModelCompatibilityManifestFile`, dan `VerifyManifestFixtures` mem-parse serta memverifikasi compatibility manifest berversi (`ManifestVersion = 2`) dengan fixture paritas ber-digest.
- `ArtifactManifest`, `CanonicalTensorManifest`, `DetectArtifactHeader`, `DetectArtifactFile`, `OpenArtifact`, `InspectArtifact`, dan `ArtifactAdapterRegistry.Statuses` mengimplementasikan kontrak artefak bersama (`ArtifactSchemaVersion = 1`). `NewDefaultArtifactAdapterRegistry` mendaftarkan adapter bawaan SafeTensors, GGUF, native, ONNX, NPY, NPZ, dan raw-manifest sebagai wrapper tipis di atas parser yang sudah ada atau parser subset terdokumentasi (TASK_39).

## Model bundle, manifest, dan kontrak artefak

- `ExportDecoderOnlyModel(plan, model, dir, ExportOptions)` menulis bundle yang dapat dimuat ulang: `config.json`, `generation_config.json`, `model.safetensors`, aset tokenizer yang diminta, dan `model-manifest.json`. `LoadModelBundle(ctx, dir, injectOpts)` memvalidasi manifest, membangun ulang indeks shard dari manifest, memuat bobot secara strict, dan menyuntikkan kembali adapter LoRA bila bundle memuatnya. Paritas round-trip dicakup oleh test dengan checkpoint sintetis yang ditulis oleh writer GoTorch sendiri.
- `ParseModelCompatibilityManifest` dan `ReadModelCompatibilityManifestFile` menerima subset manifest tertutup pada versi kontrak `2`; `VerifyManifestFixtures` mewajibkan fixture ber-digest untuk setiap dimensi paritas yang dinyatakan dan mengembalikan `interop.ErrIntegrityMismatch` bila tidak cocok. Status registry tetap `experimental`, sehingga manifest tidak dapat menyatakan `supported`.
- `DetectArtifactHeader`, `DetectArtifactFile`, `OpenArtifact`, dan `InspectArtifact` me-resolve adapter lewat `ArtifactAdapterRegistry`. Kontrak ini aditif dan parser langsung tetap tersedia: pembacaan tensor GGUF berupa float32 hasil dekuantisasi hanya untuk tipe GGML yang dapat didekode, pembacaan tensor native berasal dari payload StateDict/checkpoint yang terdekode, dan adapter ONNX hanya membaca graph embedded (data eksternal tetap memakai importer langsung).

## Batasan

- Entri matriks ONNX berstatus `StatusExperimental`; status ini menunjukkan cakupan pemetaan, bukan jaminan paritas numerik penuh.
- Konversi bobot otomatis dari format lain belum tersedia; pemuatan shard hanya menerima Safetensors yang divalidasi.
- Perakitan decoder-only dan ekspor/pemuatan model bundle dibatasi pada layout `llama`/`mistral`/`qwen2` dan tetap `experimental`; tepat satu checkpoint SmolLM2 ter-pin dikualifikasi secara lokal di balik environment gate, dan tidak ada klaim dukungan checkpoint, tokenizer, atau generation di luar subset itu.
- Kontrak artefak bersama memiliki tujuh adapter bawaan, semuanya `experimental` di `Statuses()`: SafeTensors (berkas tunggal dan shard terindeks), GGUF (subset GGML yang dapat didekode termasuk dekode penyimpanan BF16), native (payload StateDict/checkpoint), ONNX (hanya graph embedded), NPY (subset NumPy terdokumentasi), NPZ (entri zip `.npy` polos yang dibatasi), dan raw-manifest (hanya lewat manifest skema-1 eksplisit). Registrasi saja bukan klaim dukungan di luar subset tersebut.
- File dari sumber tidak tepercaya tetap harus diverifikasi checksum dan batasnya oleh aplikasi.

## Lihat juga

- [Model interoperability](../../guides/MODEL_INTEROP.md)
- [Interoperabilitas model](../../README.md)
- [Paket `tensor`](tensor.md)
