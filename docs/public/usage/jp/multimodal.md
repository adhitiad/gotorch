# `multimodal` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/multimodal`

## 概要

`multimodal` は様相（モダリティ）契約（テキスト/画像/音声/映像シーケンスとタイムスタンプ）、共通空間への様相別射影、クロスアテンション融合ブロック、デコード済みテンソルからのビデオフレームサンプリング、および vision/audio/transformer エンコーダ上に構築されたテキスト-画像/テキスト-音声/映像-テキストのスコアラーを定義します。

## 使い方

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/multimodal"
)

func main() {
	seq := multimodal.ModalitySequence{Modality: multimodal.ModalityAudio, SampleRateHz: 8000}
	fmt.Println(multimodal.IsModality(seq.Modality), seq.Validate(0))
}
```

## 契約

- `ModalityProjector` は様相特徴次元を共通次元へ射影します。そのバイアスは決定論的な様相タイプ埋め込みであり、学習可能に保持されます。
- `FusionBlock` は非因果セルフアテンション、コンテキスト系列へのクロスアテンション、フィードフォワードを実行し、それぞれ残差と正規化を伴います。
- `SampleVideoFrames` はデコード済み `[frames,H,W,C]` テンソルを FPS 比でストライドし、選択フレームごとの `Timestamp` を生成します。コンテナデコード（MP4 等）は提供されません。

## 制限

- ワークフローはシード付き小型エンコーダと合成メディアでのエンドツーエンド動作が証明されています。事前学習エンコーダに対する検索品質は主張しません。
- ビデオ入力はデコード済みフレームである必要があり、スコーラーへの音声入力はメル特徴でなければなりません。

## 関連

- [`vision` パッケージ](vision.md)
- [`audio` パッケージ](audio.md)
- [`transformer` パッケージ](transformer.md)
