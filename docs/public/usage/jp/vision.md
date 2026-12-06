# `vision` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/vision`

## 概要

`vision` は明示的なバイト数と寸法の制限付きで PNG/JPEG/GIF 画像をデコードし、補間リサイズ、チャンネル別正規化、HWC/CHW レイアウト、バッチ積み重ねの前処理を行い、パッチ埋め込みを備えた transformer エンコーダスタック上に画像エンコーダを提供します。

## 使い方

```go
package main

import (
	"bytes"
	"fmt"
	"os"

	"github.com/adhitiad/gotorch/src/vision"
)

func main() {
	data, err := os.ReadFile("photo.png")
	if err != nil {
		panic(err)
	}
	img, info, err := vision.DecodeImage(bytes.NewReader(data), vision.DefaultLimits())
	if err != nil {
		panic(err)
	}
	defer img.Close()
	fmt.Println(info.Format, info.Width, info.Height)
}
```

## 契約

- デコード境界は読み取り中のバイト数でチェックされ、その後ピクセル全面デコード前にヘッダーから幅・高さ・ピクセル数が検証されます。出力は float32 `[H,W,3]`（値域 [0,1]、アルファは除去されます）。
- 前処理は入力 dtype（float32/float64）を保持します。`VisionEncoder` は `[batch,C,H,W]` を受け取り、プールされた `[batch,hidden]` を返します。

## 制限

- PNG/JPEG/GIF のみ。ビデオコンテナのデコードは本パッケージの対象外です。
- リサイズはバイリニア補間であり、アンチエイリアシングは主張しません。

## 関連

- [`multimodal` パッケージ](multimodal.md)
- [`transformer` パッケージ](transformer.md)
