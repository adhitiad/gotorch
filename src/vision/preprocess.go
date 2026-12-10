package vision

import (
	"fmt"
	"math"

	"github.com/adhitiad/gotorch/src/dtype"
	"github.com/adhitiad/gotorch/src/errs"
	"github.com/adhitiad/gotorch/src/tensor"
)

// Kontrak tensor citra pada paket ini: layout HWC [height, width, channels]
// untuk citra tunggal dan CHW [channels, height, width] setelah ToCHW.
// Fungsi praproses menerima float32 atau float64 dan mempertahankan dtype
// masukan pada keluaran.

func readImageValues(t *tensor.Tensor) ([]float64, []int64, dtype.DType, error) {
	if t == nil {
		return nil, nil, dtype.Invalid, fmt.Errorf("%w: nil image tensor", errs.ErrInvalidArgument)
	}
	meta, err := t.Metadata()
	if err != nil {
		return nil, nil, dtype.Invalid, err
	}
	dims := append([]int64(nil), meta.Shape().Dims()...)
	if len(dims) != 3 {
		return nil, nil, dtype.Invalid, fmt.Errorf("%w: image tensor rank %d, want 3 [H,W,C]", errs.ErrInvalidShape, len(dims))
	}
	switch meta.DType() {
	case dtype.Float32:
		values, err := tensor.Read[float32](t)
		if err != nil {
			return nil, nil, dtype.Invalid, err
		}
		out := make([]float64, len(values))
		for i, v := range values {
			out[i] = float64(v)
		}
		return out, dims, dtype.Float32, nil
	case dtype.Float64:
		values, err := tensor.Read[float64](t)
		return values, dims, dtype.Float64, err
	default:
		return nil, nil, dtype.Invalid, fmt.Errorf("%w: image dtype %s (float32/float64 only)", errs.ErrUnsupportedDType, meta.DType())
	}
}

func writeImageValues(elementType dtype.DType, dims []int64, values []float64) (*tensor.Tensor, error) {
	out, err := tensor.NewTensor(elementType, dims...)
	if err != nil {
		return nil, err
	}
	if elementType == dtype.Float32 {
		converted := make([]float32, len(values))
		for i, v := range values {
			converted[i] = float32(v)
		}
		err = tensor.Write(out, converted)
	} else {
		err = tensor.Write(out, values)
	}
	if err != nil {
		_ = out.Close()
		return nil, err
	}
	return out, nil
}

// ResizeBilinear mengubah ukuran citra HWC dengan interpolasi bilinear
// konvensi align_corners=false (pusat piksel dipetakan dengan skala
// (in+0.5)/out). Pemanggil memiliki tensor hasil.
func ResizeBilinear(img *tensor.Tensor, outHeight, outWidth int64) (*tensor.Tensor, error) {
	if outHeight <= 0 || outWidth <= 0 {
		return nil, fmt.Errorf("%w: resize target %dx%d must be positive", errs.ErrInvalidShape, outWidth, outHeight)
	}
	values, dims, elementType, err := readImageValues(img)
	if err != nil {
		return nil, err
	}
	height, width, channels := dims[0], dims[1], dims[2]
	if height <= 0 || width <= 0 || channels <= 0 {
		return nil, fmt.Errorf("%w: image dims %v must be positive", errs.ErrInvalidShape, dims)
	}
	// Produk ukuran output harus diperiksa sebelum alokasi: tanpa
	// penjaga ini dimensi raksasa membungkus int64 dan loop menulis
	// ke slice kosong (panic), bukan error.
	total, ok := checkedMulInt64(outHeight, outWidth)
	if ok {
		total, ok = checkedMulInt64(total, channels)
	}
	if !ok || total > (1<<48)/8 {
		return nil, fmt.Errorf("%w: resize output %dx%dx%d overflows allocation", errs.ErrShapeOverflow, outHeight, outWidth, channels)
	}
	out := make([]float64, int(total))
	scaleY := float64(height) / float64(outHeight)
	scaleX := float64(width) / float64(outWidth)
	at := func(y, x, c int64) float64 {
		return values[(y*width+x)*channels+c]
	}
	for oy := int64(0); oy < outHeight; oy++ {
		srcY := (float64(oy)+0.5)*scaleY - 0.5
		y0 := int64(math.Floor(srcY))
		y1 := y0 + 1
		fy := srcY - float64(y0)
		clampY0 := clampIndex(y0, height)
		clampY1 := clampIndex(y1, height)
		for ox := int64(0); ox < outWidth; ox++ {
			srcX := (float64(ox)+0.5)*scaleX - 0.5
			x0 := int64(math.Floor(srcX))
			x1 := x0 + 1
			fx := srcX - float64(x0)
			clampX0 := clampIndex(x0, width)
			clampX1 := clampIndex(x1, width)
			for c := int64(0); c < channels; c++ {
				top := at(clampY0, clampX0, c)*(1-fx) + at(clampY0, clampX1, c)*fx
				bottom := at(clampY1, clampX0, c)*(1-fx) + at(clampY1, clampX1, c)*fx
				out[(oy*outWidth+ox)*channels+c] = top*(1-fy) + bottom*fy
			}
		}
	}
	return writeImageValues(elementType, []int64{outHeight, outWidth, channels}, out)
}

// checkedMulInt64 mengalikan dua int64 positif dengan deteksi overflow.
func checkedMulInt64(a, b int64) (int64, bool) {
	if a < 0 || b < 0 {
		return 0, false
	}
	if a != 0 && b > math.MaxInt64/a {
		return 0, false
	}
	return a * b, true
}

func clampIndex(v, size int64) int64 {
	if v < 0 {
		return 0
	}
	if v >= size {
		return size - 1
	}
	return v
}

// NormalizePerChannel menerapkan (x-mean[c])/std[c] per kanal.
func NormalizePerChannel(img *tensor.Tensor, mean, std []float64) (*tensor.Tensor, error) {
	values, dims, elementType, err := readImageValues(img)
	if err != nil {
		return nil, err
	}
	channels := dims[2]
	if int64(len(mean)) != channels || int64(len(std)) != channels {
		return nil, fmt.Errorf("%w: mean/std length must equal channels %d", errs.ErrInvalidArgument, channels)
	}
	for c, s := range std {
		if s == 0 {
			return nil, fmt.Errorf("%w: std for channel %d must be non-zero", errs.ErrInvalidArgument, c)
		}
	}
	out := make([]float64, len(values))
	for i, v := range values {
		c := int64(i) % channels
		out[i] = (v - mean[c]) / std[c]
	}
	return writeImageValues(elementType, dims, out)
}

// ToCHW mengubah layout [H,W,C] menjadi [C,H,W]. Pemanggil memiliki hasil.
func ToCHW(img *tensor.Tensor) (*tensor.Tensor, error) {
	values, dims, elementType, err := readImageValues(img)
	if err != nil {
		return nil, err
	}
	height, width, channels := dims[0], dims[1], dims[2]
	out := make([]float64, len(values))
	for y := int64(0); y < height; y++ {
		for x := int64(0); x < width; x++ {
			for c := int64(0); c < channels; c++ {
				out[(c*height+y)*width+x] = values[(y*width+x)*channels+c]
			}
		}
	}
	return writeImageValues(elementType, []int64{channels, height, width}, out)
}

// FromCHW mengubah layout [C,H,W] kembali menjadi [H,W,C].
func FromCHW(img *tensor.Tensor) (*tensor.Tensor, error) {
	values, dims, elementType, err := readImageValues(img)
	if err != nil {
		return nil, err
	}
	channels, height, width := dims[0], dims[1], dims[2]
	out := make([]float64, len(values))
	for c := int64(0); c < channels; c++ {
		for y := int64(0); y < height; y++ {
			for x := int64(0); x < width; x++ {
				out[(y*width+x)*channels+c] = values[(c*height+y)*width+x]
			}
		}
	}
	return writeImageValues(elementType, []int64{height, width, channels}, out)
}

// StackCHW menumpuk citra-citra CHW berukuran identik menjadi satu tensor
// batch [batch,C,H,W] siap untuk VisionEncoder. Pemanggil memiliki hasil.
func StackCHW(images []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(images) == 0 {
		return nil, fmt.Errorf("%w: no images to stack", errs.ErrInvalidArgument)
	}
	var firstDims []int64
	var firstType dtype.DType
	var all []float64
	for i, img := range images {
		values, dims, elementType, err := readImageValues(img)
		if err != nil {
			return nil, fmt.Errorf("image %d: %w", i, err)
		}
		if i == 0 {
			firstDims = dims
			firstType = elementType
		} else if elementType != firstType || len(dims) != 3 || dims[0] != firstDims[0] || dims[1] != firstDims[1] || dims[2] != firstDims[2] {
			return nil, fmt.Errorf("%w: image %d shape/dtype %v/%v differs from first %v/%v", errs.ErrInvalidShape, i, dims, elementType, firstDims, firstType)
		}
		all = append(all, values...)
	}
	outDims := []int64{int64(len(images)), firstDims[0], firstDims[1], firstDims[2]}
	return writeImageValues(firstType, outDims, all)
}

// StackBatch menumpuk citra-citra HWC berukuran identik menjadi satu tensor
// batch [batch,H,W,C]. Pemanggil memiliki hasil.
func StackBatch(images []*tensor.Tensor) (*tensor.Tensor, error) {
	if len(images) == 0 {
		return nil, fmt.Errorf("%w: no images to stack", errs.ErrInvalidArgument)
	}
	var firstDims []int64
	var firstType dtype.DType
	var all []float64
	for i, img := range images {
		values, dims, elementType, err := readImageValues(img)
		if err != nil {
			return nil, fmt.Errorf("image %d: %w", i, err)
		}
		if i == 0 {
			firstDims = dims
			firstType = elementType
		} else if elementType != firstType || len(dims) != 3 || dims[0] != firstDims[0] || dims[1] != firstDims[1] || dims[2] != firstDims[2] {
			return nil, fmt.Errorf("%w: image %d shape/dtype %v/%v differs from first %v/%v", errs.ErrInvalidShape, i, dims, elementType, firstDims, firstType)
		}
		all = append(all, values...)
	}
	outDims := []int64{int64(len(images)), firstDims[0], firstDims[1], firstDims[2]}
	return writeImageValues(firstType, outDims, all)
}
