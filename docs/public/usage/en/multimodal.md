# `multimodal` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/multimodal`

## Summary

`multimodal` defines modality contracts (text/image/audio/video sequences and timestamps), per-modality projection into a shared space, a cross-attention fusion block, video frame sampling from already-decoded tensors, and text-image / text-audio / video-text scorers built on the vision, audio, and transformer encoders.

## Usage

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

## Contracts

- `ModalityProjector` maps a modality feature dimension into the shared dimension; its bias is a deterministic per-modality type embedding and remains trainable.
- `FusionBlock` runs non-causal self-attention, cross-attention to a context sequence (queries from the main sequence, keys/values from context), and a feed-forward network, each with residual and norm.
- `SampleVideoFrames` strides over decoded `[frames,H,W,C]` tensors by FPS ratio, emits per-frame `Timestamp`s, and rejects results beyond an explicit frame bound. Container decoding (MP4 etc.) is not provided.
- Scorers return cosine-similarity matrices from pooled, projected embeddings; zero embeddings are rejected instead of scoring 0 silently.

## Limitations

- Workflows are proven end-to-end with seeded tiny encoders and synthetic media; retrieval quality against pretrained encoders is not claimed.
- Video input must already be decoded frames; audio input to scorers must already be mel features.

## See also

- [`vision` package](vision.md)
- [`audio` package](audio.md)
- [`transformer` package](transformer.md)
