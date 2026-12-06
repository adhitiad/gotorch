# `audio` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/audio`

## Summary

`audio` decodes bounded PCM WAV, resamples and frames waveforms, computes magnitude and mel spectrograms (radix-2 FFT + HTK mel filterbank), and encodes mel features with an encoder stack.

## Usage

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
	mel, err := audio.MelSpectrogram(wave, info.SampleRate, audio.MelOptions{
		FrameSize: 400, HopSize: 160, NumMels: 80,
	})
	if err != nil {
		panic(err)
	}
	defer mel.Close()
}
```

## Contracts

- WAV input is untrusted: byte and sample limits are enforced, chunk sizes are validated against the actual data, and only PCM 8/16-bit mono/stereo is accepted (stereo is downmixed by averaging).
- `ResampleLinear` is linear interpolation without anti-aliasing; callers low-pass before heavy downsampling.
- `MelSpectrogram` applies framing, an optional Hann window, FFT magnitude, and squared-power mel filtering in float64 internally, returning the input dtype.

## Limitations

- No MP3/FLAC/Ogg decoding and no float WAV.
- No streaming decode; input is read under the byte limit into memory.

## See also

- [`multimodal` package](multimodal.md)
- [`transformer` package](transformer.md)
