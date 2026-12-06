# Paket `audio`

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/audio`

## Ringkasan

`audio` mendekode WAV PCM terbatas, me-resample dan me-frame waveform, menghitung spektrogram magnitudo dan mel (FFT radix-2 + bank filter mel HTK), dan mengenkode fitur mel dengan tumpukan encoder.

## Pemakaian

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

## Kontrak

- Input WAV tidak tepercaya: batas byte dan sampel ditegakkan, ukuran chunk divalidasi terhadap data aktual, dan hanya PCM 8/16-bit mono/stereo yang diterima (stereo diturunkan dengan rata-rata).
- `ResampleLinear` adalah interpolasi linear tanpa anti-aliasing; pemanggil melakukan lowpass sebelum downsampling berat.
- `MelSpectrogram` menerapkan framing, jendela Hann opsional, magnitudo FFT, dan filter mel daya dalam float64 internal.

## Batasan

- Tidak ada decoding MP3/FLAC/Ogg dan tidak ada WAV float.
- Tidak ada decode streaming; input dibaca ke memori dalam batas byte.

## Lihat juga

- [`multimodal` package](multimodal.md)
- [`transformer` package](transformer.md)
