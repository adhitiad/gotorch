# Paket `multimodal`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/multimodal`

## Ringkasan

`multimodal` mendefinisikan kontrak modalitas (sequence teks/citra/audio/video dan timestamp), proyeksi per modalitas ke ruang bersama, blok fusi cross-attention, sampling frame video dari tensor yang sudah terdekode, dan scorer teks-citra/teks-audio/video-teks di atas encoder vision, audio, dan transformer.

## Pemakaian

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

## Kontrak

- `ModalityProjector` memetakan dimensi fitur modalitas ke dimensi bersama; biasnya adalah embedding tipe modalitas deterministik dan tetap dapat dilatih.
- `FusionBlock` menjalankan self-attention non-kausal, cross-attention ke sequence konteks, dan feed-forward, masing-masing dengan residual dan norm.
- `SampleVideoFrames` melangkah melewati tensor `[frames,H,W,C]` yang sudah terdekode sesuai rasio FPS dan menghasilkan `Timestamp` per frame terpilih; decode kontainer (MP4 dsb.) tidak disediakan.

## Batasan

- Workflow terbukti end-to-end dengan encoder kecil ter-seed dan media sintetik; kualitas retrieval terhadap encoder pretrained tidak diklaim.
- Input video harus sudah berupa frame terdekode; input audio ke scorer harus sudah berupa fitur mel.

## Lihat juga

- [`vision` package](vision.md)
- [`audio` package](audio.md)
- [`transformer` package](transformer.md)
