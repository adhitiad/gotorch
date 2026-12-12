// Package vision menyediakan decode dan praproses citra terbatas serta
// encoder vision berbasis patch untuk GoTorch. Semua input eksternal
// diperlakukan sebagai data tidak tepercaya: ukuran byte, dimensi, dan
// jumlah piksel dibatasi sebelum decode penuh terjadi.
package vision

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"math"

	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Limits membatasi decode citra. Bidang nol berarti default dari
// DefaultLimits pada bidang tersebut.
type Limits struct {
	MaxBytes  int64
	MaxWidth  int64
	MaxHeight int64
	MaxPixels int64
}

// DefaultLimits mengembalikan batas decode bawaan yang konservatif.
func DefaultLimits() Limits {
	return Limits{
		MaxBytes:  32 << 20,
		MaxWidth:  8192,
		MaxHeight: 8192,
		MaxPixels: 64 << 20,
	}
}

func (l Limits) withDefaults() Limits {
	def := DefaultLimits()
	if l.MaxBytes <= 0 {
		l.MaxBytes = def.MaxBytes
	}
	if l.MaxWidth <= 0 {
		l.MaxWidth = def.MaxWidth
	}
	if l.MaxHeight <= 0 {
		l.MaxHeight = def.MaxHeight
	}
	if l.MaxPixels <= 0 {
		l.MaxPixels = def.MaxPixels
	}
	return l
}

// Validate memeriksa batas yang diberikan eksplisit (nilai nol diizinkan
// dan berarti default).
func (l Limits) Validate() error {
	for name, v := range map[string]int64{
		"MaxBytes": l.MaxBytes, "MaxWidth": l.MaxWidth, "MaxHeight": l.MaxHeight, "MaxPixels": l.MaxPixels,
	} {
		if v < 0 {
			return fmt.Errorf("%w: %s must not be negative, got %d", errs.ErrInvalidArgument, name, v)
		}
	}
	return nil
}

// ImageInfo mendeskripsikan citra terdekode.
type ImageInfo struct {
	Format   string
	Width    int64
	Height   int64
	Channels int64
}

// DecodeImage mendekode satu citra PNG/JPEG/GIF dari r dengan batas
// Limits. Header dibaca dan divalidasi dimensinya sebelum decode piksel
// penuh. Hasilnya tensor float32 [height, width, 3] dengan nilai [0,1]
// (alpha dibuang setelah konversi non-premultiplied). Pemanggil memiliki
// tensor hasil.
func DecodeImage(r io.Reader, limits Limits) (*tensor.Tensor, ImageInfo, error) {
	if r == nil {
		return nil, ImageInfo{}, fmt.Errorf("%w: nil image reader", errs.ErrInvalidArgument)
	}
	if err := limits.Validate(); err != nil {
		return nil, ImageInfo{}, err
	}
	lim := limits.withDefaults()
	// +1 dihindari overflow pada MaxBytes=math.MaxInt64 (LimitReader
	// dengan batas negatif membaca nol byte).
	readLimit := lim.MaxBytes
	if readLimit < math.MaxInt64 {
		readLimit++
	}
	data, err := io.ReadAll(io.LimitReader(r, readLimit))
	if err != nil {
		return nil, ImageInfo{}, err
	}
	if int64(len(data)) > lim.MaxBytes {
		return nil, ImageInfo{}, fmt.Errorf("%w: image exceeds %d bytes", errs.ErrInvalidArgument, lim.MaxBytes)
	}
	return decodeImageBytes(data, lim)
}

// DecodeImageBytes adalah DecodeImage untuk byte di memori.
func DecodeImageBytes(data []byte, limits Limits) (*tensor.Tensor, ImageInfo, error) {
	if err := limits.Validate(); err != nil {
		return nil, ImageInfo{}, err
	}
	lim := limits.withDefaults()
	if int64(len(data)) > lim.MaxBytes {
		return nil, ImageInfo{}, fmt.Errorf("%w: image exceeds %d bytes", errs.ErrInvalidArgument, lim.MaxBytes)
	}
	return decodeImageBytes(data, lim)
}

func decodeImageBytes(data []byte, lim Limits) (*tensor.Tensor, ImageInfo, error) {
	config, format, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return nil, ImageInfo{}, fmt.Errorf("%w: decode image config: %v", errs.ErrInvalidArgument, err)
	}
	width, height := int64(config.Width), int64(config.Height)
	if width <= 0 || height <= 0 {
		return nil, ImageInfo{}, fmt.Errorf("%w: invalid image dimensions %dx%d", errs.ErrInvalidShape, width, height)
	}
	if width > lim.MaxWidth || height > lim.MaxHeight {
		return nil, ImageInfo{}, fmt.Errorf("%w: image dimensions %dx%d exceed %dx%d", errs.ErrInvalidArgument, width, height, lim.MaxWidth, lim.MaxHeight)
	}
	// Pembagian overflow-check: width*height tidak boleh meluap sebelum
	// dibandingkan dengan batas piksel.
	if width > lim.MaxPixels/height {
		return nil, ImageInfo{}, fmt.Errorf("%w: image pixels %dx%d exceed limit %d", errs.ErrInvalidArgument, width, height, lim.MaxPixels)
	}
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, ImageInfo{}, fmt.Errorf("%w: decode image: %v", errs.ErrInvalidArgument, err)
	}
	bounds := img.Bounds()
	w, h := int64(bounds.Dx()), int64(bounds.Dy())
	// w*h*3 harus muat dalam int sebelum alokasi: dengan MaxPixels kustom
	// raksasa, hasil kali dapat wrap negatif dan make() panic.
	if w > 0 && h > (math.MaxInt64/3)/w {
		return nil, ImageInfo{}, fmt.Errorf("%w: image dimensions %dx%d overflow element count", errs.ErrInvalidArgument, w, h)
	}
	if elems := w * h * 3; elems > int64(^uint(0)>>1) {
		return nil, ImageInfo{}, fmt.Errorf("%w: image dimensions %dx%d exceed addressable element count", errs.ErrInvalidArgument, w, h)
	}
	values := make([]float32, int(w*h*3))
	for y := int64(0); y < h; y++ {
		for x := int64(0); x < w; x++ {
			nrgba := color.NRGBAModel.Convert(img.At(bounds.Min.X+int(x), bounds.Min.Y+int(y))).(color.NRGBA)
			base := int((y*w + x) * 3)
			values[base] = float32(nrgba.R) / 255
			values[base+1] = float32(nrgba.G) / 255
			values[base+2] = float32(nrgba.B) / 255
		}
	}
	out, err := tensor.From(values, h, w, int64(3))
	if err != nil {
		return nil, ImageInfo{}, err
	}
	return out, ImageInfo{Format: format, Width: w, Height: h, Channels: 3}, nil
}
