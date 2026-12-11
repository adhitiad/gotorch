# `device` パッケージ

> ステータス: `Implemented（実装済み）`（project の正規タスク一覧外） · インポート: `github.com/adhitiad/gotorch/src/device` · API 言語: インドネシア語

## 概要

`device` はローカルデバイスの情報を報告し、デバイスが学習の要件を満たしているかを確認します。識別子はインドネシア語でエクスポートされており（`Deteksi`、`PersyaratanDefault`、`PraPelatihan`）、そのまま使用する必要があります。

## 使い方

```go
package main

import (
	"fmt"

	"github.com/adhitiad/gotorch/src/device"
)

func main() {
	info, err := device.Deteksi()
	if err != nil {
 panic(err)
	}
	persyaratan := device.PersyaratanDefault()
	pemeriksa := device.Pemeriksa{}
	penasihat := device.Penasihat{}

	fmt.Println(info.Jenis, info.CPU, info.Memori, info.Platform)
	fmt.Println(pemeriksa.Lulus(info, persyaratan))
	for _, pelanggaran := range pemeriksa.Memeriksa(info, persyaratan) {
 fmt.Println("pelanggaran:", pelanggaran)
	}
	for _, saran := range penasihat.Sarankan(info) {
 fmt.Println("saran:", saran)
	}
	device.CetakLaporan(info, persyaratan)

	if err := device.PeriksaSebelumPelatihan(&info, device.PersyaratanModelLatih()); err != nil {
 fmt.Println("belum memenuhi:", err)
	}
}
```

## 契約

- `Deteksi` はシステム構成を変更せずに CPU、メモリ、GPU、プラットフォームの情報を収集します。
- `Pemeriksa.Memeriksa` は `Pelanggaran` のリストを返します。`Lulus` は必須の違反が存在しない場合にのみ true になります。
- `PersyaratanDefault`、`PersyaratanModelLatih`、`PersyaratanModelLatihBerat` はそのまま使用できる 3 段階の要件です。
- `Penasihat.Sarankan` は参考情報であり、自動修正を保証するものではありません。
- `CetakLaporan` は標準出力に書き込みます。独自の書式が必要な場合は `String` を使用してください。

## 制限

- このパッケージはデバイスを割り当てず、バックエンドを選択せず、計算も実行しません。
- GPU 情報は受動的なものです。GoTorch のコアは GPU を必要としません。
- `the project checklist` にタスク ID がないため、必要に応じて変更は off-task として記録されます。

## 関連項目

- [`platform` パッケージ](platform.md)
- [`compute` パッケージ](compute.md)
- [公開ドキュメント](../../README.md)
