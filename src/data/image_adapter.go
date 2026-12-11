package data

import (
	"bytes"
	"context"
	"fmt"
	"image"
	"image/color"
	"io"
	"math"

	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"

	"github.com/adhitiad/gotorch/src/errs"
)

// Batas decode gambar default. Byte dibatasi saat read (sebelum decode)
// dan piksel dibatasi setelah header terbaca, sehingga file raksasa atau
// bom dekode ditolak sebelum alokasi besar.
const (
	DefaultMaxImageBytes  int64 = 32 << 20
	DefaultMaxImagePixels int64 = 1 << 26
)

// ImageDecodeOptions membatasi decode gambar. Nol berarti default;
// negatif tidak valid.
type ImageDecodeOptions struct {
	MaxBytes  int64
	MaxPixels int64
	MaxWidth  int
	MaxHeight int
}

// Validate memeriksa opsi decode gambar.
func (o ImageDecodeOptions) Validate() error {
	if o.MaxBytes < 0 || o.MaxPixels < 0 || o.MaxWidth < 0 || o.MaxHeight < 0 {
		return fmt.Errorf("%w: negative image decode limit in %+v", errs.ErrInvalidArgument, o)
	}
	return nil
}

func (o ImageDecodeOptions) maxBytes() int64 {
	if o.MaxBytes == 0 {
		return DefaultMaxImageBytes
	}
	return o.MaxBytes
}

func (o ImageDecodeOptions) maxPixels() int64 {
	if o.MaxPixels == 0 {
		return DefaultMaxImagePixels
	}
	return o.MaxPixels
}

// DecodeImage mendecode satu gambar PNG/JPEG/GIF dari r dengan batas byte
// dan piksel. Format lain yang tidak terdaftar di decoder standar
// ditolak sebagai input tidak valid.
func DecodeImage(r io.Reader, opts ImageDecodeOptions) (image.Image, error) {
	if err := opts.Validate(); err != nil {
		return nil, err
	}
	if isNil(r) {
		return nil, fmt.Errorf("%w: nil image reader", errs.ErrInvalidArgument)
	}
	maxBytes := opts.maxBytes()
	readLimit := maxBytes
	if readLimit < math.MaxInt64 {
		readLimit++
	}
	data, err := io.ReadAll(io.LimitReader(r, readLimit))
	if err != nil {
		return nil, fmt.Errorf("read image: %w", err)
	}
	if int64(len(data)) > maxBytes {
		return nil, fmt.Errorf("%w: image exceeds %d bytes", errs.ErrInvalidArgument, maxBytes)
	}
	// Batas piksel/Dimensi ditegakkan dari header (DecodeConfig)
	// sebelum decode penuh mengalokasikan pixmap: header bom
	// dekode yang sangat kecil dalam byte dapat mengklaim dimensi
	// raksasa.
	config, _, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("%w: decode image: %w", errs.ErrInvalidArgument, err)
	}
	width, height := config.Width, config.Height
	maxPixels := opts.maxPixels()
	if width > 0 && int64(height) > maxPixels/int64(width) {
		return nil, fmt.Errorf("%w: image %dx%d exceeds pixel limit %d", errs.ErrInvalidArgument, width, height, maxPixels)
	}
	if opts.MaxWidth > 0 && width > opts.MaxWidth {
		return nil, fmt.Errorf("%w: image width %d exceeds limit %d", errs.ErrInvalidArgument, width, opts.MaxWidth)
	}
	if opts.MaxHeight > 0 && height > opts.MaxHeight {
		return nil, fmt.Errorf("%w: image height %d exceeds limit %d", errs.ErrInvalidArgument, height, opts.MaxHeight)
	}
	img, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("%w: decode image: %w", errs.ErrInvalidArgument, err)
	}
	return img, nil
}

// ImagePreprocessOptions mengonfigurasi crop/resize/normalisasi deterministik.
// Dimensi nol berarti mempertahankan dimensi sumber (per sumbu untuk
// Width/Height; keduanya wajib positif bila crop salah satunya diset).
type ImagePreprocessOptions struct {
	Width       int
	Height      int
	CropWidth   int
	CropHeight  int
	Grayscale   bool
	ToUnitRange bool
}

func (o ImagePreprocessOptions) validate(srcW, srcH int) (dstW, dstH, cropW, cropH int, err error) {
	if o.Width < 0 || o.Height < 0 || o.CropWidth < 0 || o.CropHeight < 0 {
		return 0, 0, 0, 0, fmt.Errorf("%w: negative image preprocess dimension in %+v", errs.ErrInvalidArgument, o)
	}
	cropW, cropH = srcW, srcH
	if o.CropWidth > 0 || o.CropHeight > 0 {
		if o.CropWidth <= 0 || o.CropHeight <= 0 {
			return 0, 0, 0, 0, fmt.Errorf("%w: crop width and height must both be positive", errs.ErrInvalidArgument)
		}
		if o.CropWidth > srcW || o.CropHeight > srcH {
			return 0, 0, 0, 0, fmt.Errorf("%w: crop %dx%d exceeds source %dx%d", errs.ErrInvalidArgument, o.CropWidth, o.CropHeight, srcW, srcH)
		}
		cropW, cropH = o.CropWidth, o.CropHeight
	}
	dstW, dstH = cropW, cropH
	if o.Width > 0 {
		dstW = o.Width
	}
	if o.Height > 0 {
		dstH = o.Height
	}
	if int64(dstW) > math.MaxInt64/int64(dstH) {
		return 0, 0, 0, 0, fmt.Errorf("%w: image element count overflows int64", errs.ErrInvalidArgument)
	}
	return dstW, dstH, cropW, cropH, nil
}

// PreprocessImage menerapkan center-crop (bila diset), resize
// nearest-neighbor deterministik, dan normalisasi opsional, lalu
// mengembalikan Sample berisi pixels []float32 row-major HWC (atau HW
// untuk grayscale) beserta dimensi sumber dan hasil.
func PreprocessImage(ctx context.Context, img image.Image, opts ImagePreprocessOptions) (Sample, error) {
	if err := checkContext(ctx); err != nil {
		return Sample{}, err
	}
	if isNil(img) {
		return Sample{}, fmt.Errorf("%w: nil image", errs.ErrInvalidArgument)
	}
	bounds := img.Bounds()
	srcW, srcH := bounds.Dx(), bounds.Dy()
	if srcW <= 0 || srcH <= 0 {
		return Sample{}, fmt.Errorf("%w: empty image bounds %v", errs.ErrInvalidArgument, bounds)
	}
	dstW, dstH, cropW, cropH, err := opts.validate(srcW, srcH)
	if err != nil {
		return Sample{}, err
	}
	cropX := bounds.Min.X + (srcW-cropW)/2
	cropY := bounds.Min.Y + (srcH-cropH)/2
	channels := 3
	mode := "rgb"
	if opts.Grayscale {
		channels = 1
		mode = "gray"
	}
	// validate() hanya memeriksa hasil kali W*H; faktor kanal wajib ikut
	// diperiksa agar hasil kali penuh tidak wrap negatif melewati cek
	// batas int di bawah.
	pixelsWH := int64(dstW) * int64(dstH)
	if pixelsWH > math.MaxInt64/int64(channels) {
		return Sample{}, fmt.Errorf("%w: image element count overflows int64", errs.ErrInvalidArgument)
	}
	elements := pixelsWH * int64(channels)
	if elements < 0 || elements > math.MaxInt {
		return Sample{}, fmt.Errorf("%w: image element count %d exceeds int range", errs.ErrInvalidArgument, elements)
	}
	pixels := make([]float32, int(elements))
	scale := float32(1)
	if opts.ToUnitRange {
		scale = 1.0 / 255.0
	}
	for y := 0; y < dstH; y++ {
		if err := checkContext(ctx); err != nil {
			return Sample{}, err
		}
		srcY := cropY + (y*cropH)/dstH
		for x := 0; x < dstW; x++ {
			srcX := cropX + (x*cropW)/dstW
			base := (y*dstW + x) * channels
			if opts.Grayscale {
				gray := color.GrayModel.Convert(img.At(srcX, srcY)).(color.Gray)
				pixels[base] = float32(gray.Y) * scale
			} else {
				r, g, b, _ := img.At(srcX, srcY).RGBA()
				pixels[base] = float32(uint8(r>>8)) * scale
				pixels[base+1] = float32(uint8(g>>8)) * scale
				pixels[base+2] = float32(uint8(b>>8)) * scale
			}
		}
	}
	return NewSample(map[string]any{
		"pixels":         pixels,
		"image_width":    int64(dstW),
		"image_height":   int64(dstH),
		"image_channels": int64(channels),
		"image_mode":     mode,
		"source_width":   int64(srcW),
		"source_height":  int64(srcH),
	})
}

// DecodeAndPreprocessImage mendecode gambar dari r dengan batas decode lalu
// menerapkan PreprocessImage.
func DecodeAndPreprocessImage(ctx context.Context, r io.Reader, decodeOpts ImageDecodeOptions, preOpts ImagePreprocessOptions) (Sample, error) {
	if err := checkContext(ctx); err != nil {
		return Sample{}, err
	}
	img, err := DecodeImage(r, decodeOpts)
	if err != nil {
		return Sample{}, err
	}
	return PreprocessImage(ctx, img, preOpts)
}
