package vision

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"testing"
)

func FuzzDecodeImageBytes(f *testing.F) {
	img := image.NewRGBA(image.Rect(0, 0, 2, 2))
	img.Set(0, 0, color.NRGBA{255, 0, 0, 255})
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		f.Fatalf("encode seed png: %v", err)
	}
	f.Add(buf.Bytes())
	f.Add([]byte("not an image"))
	f.Add([]byte(nil))

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 1<<20 {
			return
		}
		tensorValue, _, err := DecodeImageBytes(data, DefaultLimits())
		if err != nil {
			return
		}
		_ = tensorValue.Close()
	})
}
