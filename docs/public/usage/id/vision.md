# Paket `vision`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/vision`

## Ringkasan

`vision` mendekode citra PNG/JPEG/GIF dengan batas byte dan dimensi eksplisit, mempraprosesnya (resize bilinear, normalisasi per kanal, layout HWC/CHW, penumpukan batch), dan mengenkode citra dengan encoder vision berbasis patch embedding di atas tumpukan encoder transformer.

## Pemakaian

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

## Kontrak

- Batas decode memeriksa ukuran byte saat membaca, lalu lebar/tinggi/jumlah piksel dari header sebelum decode piksel penuh. Keluaran float32 `[H,W,3]` dalam [0,1] dengan alpha dibuang.
- Praproses mempertahankan dtype masukan (float32/float64); `VisionEncoder` menerima `[batch,C,H,W]` dan menghasilkan pooled `[batch,hidden]`.

## Batasan

- Hanya PNG/JPEG/GIF. Decode kontainer video bukan bagian paket ini.
- Resize adalah bilinear tanpa klaim anti-aliasing.

## Lihat juga

- [`multimodal` package](multimodal.md)
- [`transformer` package](transformer.md)
