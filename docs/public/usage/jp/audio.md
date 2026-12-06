# `audio` パッケージ

> ステータス: `Implemented（実装済み）` · インポート: `github.com/adhitiad/gotorch/src/audio`

## 概要

`audio` は制限付きの PCM WAV をデコードし、波形のリサンプリングとフレーミングを行い、マグニチュードおよびメルスペクトログラム（基数2 FFT + HTK メルフィルタバンク）を計算し、メル特徴をエンコーダスタックで符号化します。

## 使い方

```go
package main

import (
	"fmt"
	"os"

	"github.com/adhitiad/gotorch/src/audio"
)

func main() {
	f, err := os.Open("clip.wav")
	if err != nil {
		panic(err)
	}
	defer f.Close()
	wave, info, err := audio.DecodeWAV(f, audio.DefaultWavLimits())
	if err != nil {
		panic(err)
	}
	defer wave.Close()
	fmt.Println(info.SampleRate, info.NumSamples)
}
```

## 契約

- WAV 入力は信頼できないものとして扱われます：バイト数とサンプル数の制限が適用され、チャンクサイズが実際のデータに対して検証され、PCM 8/16 ビットのモノラル/ステレオのみが受理されます（ステレオは平均化されます）。
- `ResampleLinear` はアンチエイリアシングなしの線形補間です。大きなダウンサンプリング前にはローパスを行ってください。
- `MelSpectrogram` はフレーミング、任意の Hann 窓、FFT マグニチュード、パワーメルフィルタリングを内部 float64 で適用します。

## 制限

- MP3/FLAC/Ogg のデコードや float WAV には対応していません。
- ストリーミングデコードはなく、入力はバイト制限内でメモリに読み込まれます。

## 関連

- [`multimodal` パッケージ](multimodal.md)
- [`transformer` パッケージ](transformer.md)
