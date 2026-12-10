package vision

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"math"
	"testing"

	"github.com/adhitiad/gotorch/src/tensor"
)

// Dimensi output raksasa yang produknya overflow int64 harus ditolak
// dengan error sebelum alokasi, bukan panic makeslice/index.
func TestBughuntResizeBilinearOverflow(t *testing.T) {
	img, err := tensor.From([]float32{1, 2, 3}, 1, 1, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer img.Close()
	if _, err := ResizeBilinear(img, 1<<32, 1<<32); err == nil {
		t.Fatal("ResizeBilinear 2^32x2^32 diterima, want error overflow")
	}
}

// Limit MaxBytes = MaxInt64 tidak boleh membungkus LimitReader menjadi
// negatif (yang membaca nol byte); PNG valid harus berhasil decode.
func TestBughuntDecodeImageMaxInt64Limit(t *testing.T) {
	src := image.NewRGBA(image.Rect(0, 0, 2, 2))
	src.Set(0, 0, color.RGBA{R: 255, A: 255})
	var buf bytes.Buffer
	if err := png.Encode(&buf, src); err != nil {
		t.Fatal(err)
	}
	out, info, err := DecodeImage(bytes.NewReader(buf.Bytes()), Limits{MaxBytes: math.MaxInt64})
	if err != nil {
		t.Fatalf("DecodeImage MaxInt64 limit: %v", err)
	}
	defer out.Close()
	if info.Width != 2 || info.Height != 2 {
		t.Fatalf("info=%+v, want 2x2", info)
	}
}
