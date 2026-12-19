# cabi パッケージ

> Status: `Experimental` · Import: `github.com/adhitiad/gotorch/src/cabi` · 言語: 日本語

## 概要

GoTorch のオプトインなフラット C ABI FFI エクスポート（ADR-0024、v2 サーフェスは ADR-0025）の
Pure Go コア：テンソル・グラフ・グラフ値のためのミューテックス付き不透明ハンドルテーブル、エラーコードと
最終エラーストア、float32/float64 テンソルのライフサイクル、Pure Go 参照バックエンド上の
ブロードキャスト付き要素ごとの演算と rank-2 matmul、そして graph ごとのコンパイルキャッシュを備えた
グラフ構築/実行。パッケージ自体は zero-CGO であり、cgo shim（`cmd/gotorch-cabi`、build tag
`gotorch_cabi`）は別のオプトイン build ターゲットである。

## 使用法

```bash
go doc github.com/adhitiad/gotorch/src/cabi
go test ./src/cabi -count=1
# 共有ライブラリは別途ビルドする（C ツールチェーンが必要）:
go build -tags gotorch_cabi -buildmode=c-shared -o gotorch_cabi ./cmd/gotorch-cabi
```

## 契約

- ハンドルは不透明な `uint64` であり、`0` は null/失敗を示す。非ゼロのハンドルはすべて呼び出し側が所有し、
  `TensorFree` で正確に1回解放しなければならない（テンソルとグラフ）；グラフ値ハンドルはグラフとともに
  破棄され、直接の解放は拒否される。double-free/use-after-free は `GT_ERR_INVALID_HANDLE` を返し、
  クラッシュしない。
- すべてのバッファデータは ABI 境界を越えてコピーされる（aliasing なし、共有メモリなし）。graph execute は
  同期呼び出し中のみ入力テンソルを借用し、出力抽出後に中間生成テンソルを内部でクローズする。
- エラーコードは `GT_OK`/負の `GT_ERR_*`（`GT_ERR_DTYPE_MISMATCH` を含む）；
  `SetLastError`/`RecordPanic`/`LastErrorSnapshot` が shim の panic containment を支える —
  Go の panic は ABI を越えない。
- 信頼できない C 入力は割り当て前に境界検証される：要素数（`MaxTensorElements` = 2^28）、shape rank
  （`MaxShapeRank` = 32）、graph ノード/値数（`MaxGraphNodes`/`MaxGraphValues`）、graph 名長さ
  （`MaxGraphNameBytes` = 1024）。
- 演算は Pure Go 参照バックエンドで実行される：portable、決定論的、並行安全；v2 は float32/float64 のみ。
- graph execute は graph ハンドルごとに1回コンパイルする（plan + executor + registry をキャッシュ）；
  変更はキャッシュを無効化する；1つの graph に対する実行は内部で直列化され、異なる graph は並行実行できる。
- デフォルトの build グラフ（`go build ./...`、`CGO_ENABLED=0`）はこのパッケージを変更なく含む —
  C ツールチェーンは tag 付き shim でのみ必要である。

## 制限

- v2 サーフェスのみ：float16/bfloat16/整数 dtype なし、matmul ブロードキャストなし、graph の定数/ノード属性なし、
  graph コンパイルは `MaxWorkers=1` でスロット再利用なし、cancellation/timeout なし、GPU バックエンドカーネルなし。

## 検証

```bash
go test ./src/cabi -count=1
CGO_ENABLED=0 go build ./...
```

## 関連項目

- [Polyglot 相互運用性ガイド](../../guides/POLYGLOT_INTEROPERABILITY.md) · [`cmd/gotorch-cabi` 実行ファイル](cmd-gotorch-cabi.md) · [`compute` パッケージ](compute.md) · [`compiler` パッケージ](compiler.md)