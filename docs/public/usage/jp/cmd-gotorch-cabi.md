# `cmd/gotorch-cabi` 実行ファイル

> ステータス: `Experimental` · パス: `cmd/gotorch-cabi/main.go`

## 概要

GoTorch のオプトインなフラット C ABI 共有ライブラリターゲット（ADR-0024；v2 は ADR-0025）。
これは CLI ではなく build アーティファクトである：ビルドすると FFI コンシューマ（C、C++、Python
ctypes/cffi、C# P/Invoke、Rust）向けの `gotorch_cabi.dll`/`.so` と生成 C ヘッダーが得られる。
すべてのロジックは Pure Go の `cabi` パッケージにあり、このコマンドは各境界で panic containment と
信頼できない C 入力の境界付き変換を備えた薄い cgo `//export` shim である。build tag なしでは
no-op stub としてコンパイルされ、`go build ./...` は C ツールチェーンを一切不要とする。

## 使い方

```bash
# CGo + C ツールチェーン（gcc/clang/zig cc）が必要；core は zero-CGO のまま。
go build -tags gotorch_cabi -buildmode=c-shared -o gotorch_cabi ./cmd/gotorch-cabi
# 安定したコンシューマ契約: src/cabi/gotorch.h（ABI バージョン 20000）
# Linux 資格取得: cabi-export CI ジョブ（AMD64 + ARM64）
```

## 契約

- v2 サーフェス：テンソルライフサイクル（f32/f64）、ブロードキャスト付き要素ごとの演算、rank-2 matmul、
  graph ごとのコンパイルキャッシュを備えたグラフ構築+実行、閉じた `GT_OP_*` オPCODE集合。
- すべてのエクスポートは `GT_OK`/負のコード、または失敗時に `0` ハンドルを返す；panic は
  `GT_ERR_PANIC` となり ABI を越えない；C 入力は割り当て前に境界検証される。
- tag なしではコマンドは no-op stub としてビルドされる — デフォルトの build グラフは zero-CGO のまま。

## 制限

- CLI として実行できない（`main` は no-op）；リンクされるためのターゲットである。
- float32/float64 のみ；graph の定数/属性なし；cancellation なし。
- Linux サポートは `cabi-export` CI ジョブの初回 green run 後にのみ資格取得される
  （執筆時点では未資格）。

## 関連項目

- [`cabi` パッケージ](cabi.md)
- [Polyglot 相互運用性ガイド](../../guides/POLYGLOT_INTEROPERABILITY.md)
- [ADR-0024](../../adr/0024-opt-in-flat-c-abi-export.md) · [ADR-0025](../../adr/0025-c-abi-v2-dtype-broadcast-graph.md)