# `vision` package

> Status: `Implemented` · Import: `github.com/adhitiad/gotorch/src/vision`

## Summary

`vision` decodes PNG/JPEG/GIF images under explicit byte and dimension limits, preprocesses them (bilinear resize, per-channel normalization, HWC/CHW layouts, batch stacking), and encodes images with a patch-embedding vision encoder built on the transformer encoder stack.

## Usage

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
	resized, err := vision.ResizeBilinear(img, 224, 224)
	if err != nil {
		panic(err)
	}
	defer resized.Close()
}
```

## Contracts

- Decode bounds are checked before pixel decoding: byte size while reading, then width/height/pixel count from the image header. Output is float32 `[H,W,3]` in [0,1] with alpha dropped.
- Preprocessing preserves the input dtype (float32/float64) and layout contract of each helper; `VisionEncoder` consumes `[batch,C,H,W]` and returns mean-pooled `[batch,hidden]`.
- Patch embedding is a strided Conv2D; the encoder adds learned positions or attention-internal RoPE depending on `VisionEncoderConfig.Position`.

## Limitations

- PNG/JPEG/GIF only. Video container decoding is not part of this package.
- Resize is bilinear without anti-aliasing claims.

## See also

- [`multimodal` package](multimodal.md)
- [`transformer` package](transformer.md)
