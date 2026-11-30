# `interop` パッケージ

> ステータス: `部分実装` — 互換性マトリクス（the interoperability matrix）、Safetensors（the Safetensors reader and writer）、バージョン付きネイティブ形式（the native container）、ONNX インポート/エクスポート（ONNX import and export）、パリティテストと制限のドキュメント（byte-level fixtures and the compatibility boundary）、Hugging Face config（Hugging Face metadata parsing）、Safetensors のシャーディングされたインデックス（sharded weight loading）は利用可能。モデルマニフェストと Go ネイティブ変換ワークフロー（compatibility manifests and the direct Go workflow）は計画中 · インポート: `github.com/adhitiad/gotorch/src/interop`

## 概要

`interop` は既知の形式、オペレーター/dtype のマトリクス、リソース制限、Safetensors の reader/writer、バージョン付きネイティブ形式、ONNX のインポート/エクスポート、Hugging Face config の解析器を定義します。外部ファイルはすべて信頼できないデータとして扱われ、明示的な上限付きで読み取られます。

## 利用可能な使い方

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

func main {
	if err := interop.ValidateMatrix; err != nil {
 panic(err)
	}
	fmt.Println(interop.Summary)

	if err := interop.ValidateDType(interop.FormatSafetensors, "F32"); err != nil {
 panic(err)
	}
	mapping, ok := interop.LookupOperator("Add", 13)
	fmt.Println(ok, mapping.Status, mapping.SupportsDType(dtype.Float32))

	limits := interop.DefaultSafetensorsLimits
	weight, err := tensor.From([]float32{1, 2, 3, 4}, 2, 2)
	if err != nil {
 panic(err)
	}
	defer weight.Close

	path := filepath.Join(os.TempDir, "gotorch-contoh.safetensors")
	entries := []interop.SafetensorsWriteEntry{{Name: "fc.weight", Tensor: weight}}
	if err := interop.WriteSafetensorsFile(path, entries, map[string]string{"format": "contoh"}, limits); err != nil {
 panic(err)
	}

	file, err := interop.ReadSafetensorsFile(path, limits)
	if err != nil {
 panic(err)
	}
	meta, found := file.Metadata("fc.weight")
	fmt.Println(file.Names, meta, found)
	restored, err := file.Tensor("fc.weight")
	if err != nil {
 panic(err)
	}
	defer restored.Close

	var limitErr *interop.ResourceLimitError
	small := limits
	small.MaxTensors = 0
	if err := interop.WriteSafetensorsFile(path, entries, nil, small); errors.As(err, &limitErr) {
 fmt.Println("ditolak:", limitErr.Limit)
	}
}
```
### ONNX のインポート/エクスポート

次の例では、小さな ONNX graph を作成して書き出し、再度インポートし、エクスポートします。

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

func main {
	model, err := interop.NewONNXModel(8, 13, "contoh")
	if err != nil {
 panic(err)
	}
	defer model.Close

	weight, err := tensor.From([]float32{2, 3}, 2)
	if err != nil {
 panic(err)
	}
	defer weight.Close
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
	path := filepath.Join(os.TempDir, "gotorch-contoh.onnx")
	if err := os.WriteFile(path, data, 0o644); err != nil {
 panic(err)
	}

	imported, err := interop.ImportONNX(path, interop.DefaultONNXLimits)
	if err != nil {
 panic(err)
	}
	defer imported.Close
	exportPath := filepath.Join(os.TempDir, "gotorch-contoh-ekspor.onnx")
	if err := interop.ExportONNX(exportPath, imported); err != nil {
 panic(err)
	}
	fmt.Println("onnx nodes:", len(imported.Nodes), "exported:", filepath.Base(exportPath))
}
```

## 現在の契約

- 既知の `Format`: `FormatONNX`、`FormatSafetensors`、`FormatNative`、`FormatHuggingFace`。`SupportStatus`: `StatusPlanned`、`StatusExperimental`、`StatusSupported`、`StatusUnsupported`。
- `ValidateMatrix` は内部マトリクスの整合性を確認します。`Summary` は形式とステータスごとのエントリ数を要約します。
- `LookupOperator` と `ValidateOperator` はオペレーター名、opset、dtype を使用します。`OpsetOpen` は上限がないことを意味します。
- `DefaultSafetensorsLimits` はファイル/ヘッダのサイズ、テンソル数、rank、要素数、文字列を制限します。`ResourceLimitError` は `errors.As` または `IsResourceLimit` で識別できます。
- reader は不正な形式のヘッダ、名前の重複、未知の dtype、ファイル範囲外のレンジを拒否します。`Tensor(name)` は呼び出し側が所有する新しいテンソルを返します。
- writer は同じ上限で JSON メタデータを書き込みます。ユーザーメタデータは `__metadata__` キーの下に保存されます。
- `MarshalNative`、`ParseNative`、`ReadNativeFile`、`WriteNativeFile` は整合性ダイジェスト付きのバージョン付きネイティブ形式を提供します。
- `NewONNXModel`、`SetInitializer`、`AddInput`、`AddOutput`、`AddNode`、`MarshalONNX`、`ImportONNX`、`ExportONNX` は `ONNXLimits` と明示的な上限付きで利用できます。
- `ReadHuggingFaceConfigFile`、`ParseHuggingFaceConfig`、`ResolveHuggingFacePlan` は config/generation メタデータを登録済みアーキテクチャにマッピングします。
- `ParseSafetensorsIndex`、`ReadSafetensorsIndexFile`、`LoadSafetensorsWeights` は Safetensors のシャーディングされたインデックスと、上限付きの重み読み込みを提供します。欠落/予期しないキーの診断と決定的なマッピングを含みます。

## 計画中の契約（compatibility manifests and the direct Go workflow）

`the project checklist` でまだ `[ ]` のタスク: compatibility manifests モデルマニフェスト、the direct Go workflow Go ネイティブ変換ワークフロー。このコミットでは、これら 2 つに対する安定した公開 API はありません。

以下の例はこのコミットでは **未利用不可 / コンパイル不可** です。仮想的な契約であり、本番コードにコピーしないでください。

```go
// BELUM TERSEDIA / TIDAK DAPAT DIKOMPILASI — kontrak rencana compatibility manifests and the direct Go workflow.
// manifest, err := interop.NewModelManifest("...", nil)
// if err := interop.ConvertGoNative(manifest, outputDir); err != nil { return err }
```

## 制限

- ONNX マトリクスのエントリは `StatusExperimental` です。このステータスはマッピングの範囲を示し、完全な数値的パリティを保証するものではありません。
- 他の形式からの重みの自動変換はありません。シャード読み込みは検証済みの Safetensors のみを受け付けます。
- 信頼できないソースからのファイルについては、アプリケーションがチェックサムと上限を検証する必要があります。

## 関連項目

- [モデルの相互運用](../../guides/MODEL_INTEROP.md)
- [モデル相互運用](../../README.md)
- [`tensor` パッケージ](tensor.md)
