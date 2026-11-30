# Paket `interop`

> Status: `Parsial` — matrix kompatibilitas (P11-001), Safetensors (P11-002), format native (P11-003), impor/ekspor ONNX (P11-004/P11-005), parity test dan dokumentasi batas (P11-006/P11-007), config Hugging Face (P11-008), dan sharded index Safetensors (P11-009) tersedia; manifest model dan workflow konversi Go-native (P11-010–P11-011) masih direncanakan · Import: `github.com/adhitiad/gotorch/src/interop`

## Ringkasan

`interop` mendefinisikan format yang dikenal, matriks operator/dtype, pembatas sumber daya, reader/writer Safetensors, format native berversi, impor/ekspor ONNX, dan parser config Hugging Face. Semua file eksternal diperlakukan sebagai data tidak tepercaya dan dibaca dengan batas eksplisit.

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
- `ValidateMatrix()` memastikan matriks internal konsisten; `Summary()` merangkum jumlah entri per format dan status.
- `LookupOperator` dan `ValidateOperator` memakai nama operator, opset, dan dtype; `OpsetOpen` berarti tidak ada batas atas.
- `DefaultSafetensorsLimits()` membatasi ukuran file/header, jumlah tensor, rank, elemen, dan string. `ResourceLimitError` dapat dikenali lewat `errors.As` atau `IsResourceLimit`.
- Reader menolak header malformed, duplikat nama, dtype tidak dikenal, dan rentang di luar file. `Tensor(name)` mengembalikan tensor baru milik pemanggil.
- Writer menuliskan metadata JSON dengan batas yang sama; metadata pengguna disimpan di bawah kunci `__metadata__`.
- `MarshalNative`, `ParseNative`, `ReadNativeFile`, dan `WriteNativeFile` menyediakan format native berversi dengan digest integritas.
- `NewONNXModel`, `SetInitializer`, `AddInput`, `AddOutput`, `AddNode`, `MarshalONNX`, `ImportONNX`, dan `ExportONNX` tersedia dengan `ONNXLimits` dan batas eksplisit.
- `ReadHuggingFaceConfigFile`, `ParseHuggingFaceConfig`, dan `ResolveHuggingFacePlan` memetakan config/metadata generation ke arsitektur terdaftar.
- `ParseSafetensorsIndex`, `ReadSafetensorsIndexFile`, dan `LoadSafetensorsWeights` menyediakan indeks shard Safetensors dan pemuatan bobot dengan batas, diagnostik kunci hilang/tidak terduga, serta pemetaan deterministik.

## Kontrak yang direncanakan (P11-010–P11-011)

Task yang masih `[ ]` di `docs/TASK.md`: `P11-010` manifest model dan `P11-011` workflow konversi Go-native. Belum ada API publik yang stabil untuk keduanya pada commit ini.

Contoh di bawah **hipotetis dan tidak dapat dikompilasi** pada commit ini. Jangan menyalinnya ke kode produksi.

```go
// BELUM TERSEDIA / TIDAK DAPAT DIKOMPILASI — kontrak rencana P11-010/P11-011.
// manifest, err := interop.NewModelManifest("...", nil)
// if err := interop.ConvertGoNative(manifest, outputDir); err != nil { return err }
```

## Batasan

- Entri matriks ONNX berstatus `StatusExperimental`; status ini menunjukkan cakupan pemetaan, bukan jaminan paritas numerik penuh.
- Konversi bobot otomatis dari format lain belum tersedia; pemuatan shard hanya menerima Safetensors yang divalidasi.
- File dari sumber tidak tepercaya tetap harus diverifikasi checksum dan batasnya oleh aplikasi.

## Lihat juga

- [Model interoperability](../../MODEL_INTEROP.md)
- [Daftar task P11](../../TASK.md#p11--model-interoperability)
- [Paket `tensor`](tensor.md)
